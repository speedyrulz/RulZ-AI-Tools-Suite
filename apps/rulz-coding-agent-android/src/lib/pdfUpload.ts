// Attaching PDFs and pictures from the phone: the upload queue and its rules, as plain code so it can be tested
// without a phone or a computer. The computer's side is src/main/agent/attachments.ts in the desktop app.
// (Older names say "pdf": that is all that could be attached at first.)
//
// A file's way: added (its chip shows at once) → its first bytes tell what it is, and whether it can go → a picture is
// made small (pictureShrink.ts) → uploaded. A picture's own bytes are never uploaded, on any path: it goes only from `small`.
import { create, type StoreApi, type UseBoundStore } from 'zustand'
import { MAX_IMAGE_INPUT_BYTES, MAX_IMAGES_PER_MESSAGE, MAX_PDF_ATTACH_BYTES, MAX_PDFS_PER_MESSAGE, type PdfAttachment } from '@shared/pdf'
import { isUnknownChannel } from './modeLogic'
import { fileKind, HEAD_BYTES, isPicture, sendName, ShrinkError, type FileKind, type SmallPicture } from './pictureShrink'

/** Something to upload: a File from the system picker, read slice by slice. */
export interface PdfSource {
  name: string
  size: number
  /** What the phone calls it. Never trusted: its first bytes decide. */
  type?: string
  slice: (start: number, end: number) => Promise<Uint8Array>
  /** Lets go of the file (a shared one: the phone's hold on it) once it is uploaded or dropped. */
  release?: () => void
}

export interface PdfDeps {
  begin: (projectPath: string, name: string, bytes: number) => Promise<{ uploadId: string; chunkBytes: number }>
  chunk: (uploadId: string, index: number, base64: string) => Promise<void>
  end: (uploadId: string) => Promise<PdfAttachment>
  remove: (projectPath: string, id: string) => Promise<void>
  /** The computer turned out to be too old for PDFs, so what was picked or waiting to go was dropped: say so. */
  onOlder?: () => void
  /** Whether the computer takes pictures; null while that isn't known (not connected). Missing: it doesn't. */
  pictures?: () => boolean | null
  /** Makes a picture small and new (shrinkPicture). Called for one picture at a time. */
  shrink?: (bytes: Uint8Array) => Promise<SmallPicture>
  /** A file that was added can't go after all, and its chip is gone: say why. */
  onProblem?: (text: string) => void
}

export const TOO_OLD_FOR_PDFS = 'RulZ Coding Agent on your computer is too old to take PDFs from this phone. Update it there.'
export const TOO_OLD_FOR_PICTURES = 'RulZ Coding Agent on your computer is too old to take pictures from this phone. Update it there.'

/** A picture may be this big on the phone: it is made small before it is sent. (A PDF: MAX_PDF_ATTACH_BYTES.) */
export const MAX_PICTURE_FILE_BYTES = 30 * 1024 * 1024

export type ChipState = 'queued' | 'preparing' | 'uploading' | 'ready' | 'error'

export interface PdfChip {
  key: string
  name: string
  /** Missing until the file's first bytes were read. */
  kind?: 'pdf' | 'image'
  /** What is sent: for a picture 0 until it was made small. */
  bytes: number
  /** Bytes sent so far (while uploading). */
  sent: number
  state: ChipState
  error?: string
  /** Trying again can't help. */
  final?: boolean
  /** A reason a ready chip could not be removed on the computer. */
  note?: string
  attachment?: PdfAttachment
}

const mb = (n: number): string => `${Math.round(n / 1024 / 1024)} MB`

/** The chunks of a file: in order, the last one short. */
export function planChunks(size: number, chunkBytes: number): { index: number; start: number; end: number }[] {
  const out: { index: number; start: number; end: number }[] = []
  if (!(size > 0) || !(chunkBytes > 0)) return out
  for (let start = 0, index = 0; start < size; start += chunkBytes, index++) out.push({ index, start, end: Math.min(size, start + chunkBytes) })
  return out
}

/** Base64 of bytes, without spreading a big array into one call (that overflows the stack). Blocks are multiples of 3 bytes, so they join without padding. */
export function base64Of(bytes: Uint8Array): string {
  // Newer WebViews do it themselves, faster.
  const own = bytes as Uint8Array & { toBase64?: () => string }
  if (typeof own.toBase64 === 'function') return own.toBase64()
  const BLOCK = 3 * 4096
  const parts: string[] = []
  for (let i = 0; i < bytes.length; i += BLOCK) {
    parts.push(btoa(String.fromCharCode.apply(null, bytes.subarray(i, i + BLOCK) as unknown as number[])))
  }
  return parts.join('')
}

/** Why a file can't go along. */
export type Refusal = 'manyPdfs' | 'manyPictures' | 'bigPdf' | 'bigPicture' | 'oldForPictures' | 'heic' | 'avif' | 'gif' | 'other' | 'notPdf'

/**
 * Whether a file of this kind can go with the message; null when it can. `have`: what the message already has.
 * `pictures`: whether the computer takes them (null: not known now, so not refused for that).
 */
export function refusalOf(f: { size: number; kind: FileKind }, have: { pdfs: number; pictures: number }, pictures: boolean | null): Refusal | null {
  if (f.kind === 'pdf') return f.size > MAX_PDF_ATTACH_BYTES ? 'bigPdf' : have.pdfs >= MAX_PDFS_PER_MESSAGE ? 'manyPdfs' : null
  if (isPicture(f.kind)) {
    if (pictures === false) return 'oldForPictures'
    return f.size > MAX_PICTURE_FILE_BYTES ? 'bigPicture' : have.pictures >= MAX_IMAGES_PER_MESSAGE ? 'manyPictures' : null
  }
  return pictures === false ? 'notPdf' : f.kind
}

/** "a.jpg", "a.jpg and b.jpg", "a.jpg, b.jpg and 5 more". */
export function nameList(names: string[]): string {
  if (names.length > 3) return `${names[0]}, ${names[1]} and ${names.length - 2} more`
  return names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names.at(-1)}` : (names[0] ?? '')
}

/** One sentence per reason, however many files there are (someone may pick a whole album). */
export function refusalSentences(refused: { name: string; why: Refusal }[]): string[] {
  const by = new Map<Refusal, string[]>()
  for (const { name, why } of refused) by.set(why, [...(by.get(why) ?? []), name])
  return [...by].map(([why, names]) => {
    const list = nameList(names)
    const one = names.length === 1
    const is = one ? 'is' : 'are'
    switch (why) {
      case 'manyPdfs':
        return `A message can have at most ${MAX_PDFS_PER_MESSAGE} PDFs, so ${list} ${one ? 'was' : 'were'} left out.`
      case 'manyPictures':
        return `A message can have at most ${MAX_IMAGES_PER_MESSAGE} pictures, so ${list} ${one ? 'was' : 'were'} left out.`
      case 'bigPdf':
        return `${list} ${is} bigger than ${mb(MAX_PDF_ATTACH_BYTES)}.`
      case 'bigPicture':
        return `${list} ${is} bigger than ${mb(MAX_PICTURE_FILE_BYTES)}.`
      case 'oldForPictures':
        return TOO_OLD_FOR_PICTURES
      case 'heic':
        return `${list} ${one ? 'is a HEIC photo' : 'are HEIC photos'}, which can't be sent. Save ${one ? 'a copy' : 'copies'} as JPEG, or send ${one ? 'a screenshot of it' : 'screenshots of them'}.`
      case 'avif':
        return `${list} ${one ? 'is an AVIF picture' : 'are AVIF pictures'}, which can't be sent. Save ${one ? 'a copy' : 'copies'} as JPEG, or send ${one ? 'a screenshot of it' : 'screenshots of them'}.`
      case 'gif':
        return `${list} ${one ? 'is a GIF' : 'are GIFs'}, which can't be sent. Pictures can be PNG, JPEG or WebP.`
      case 'other':
        return `${list} ${one ? 'is not a PDF or a picture' : 'are not PDFs or pictures'} (PNG, JPEG or WebP).`
      case 'notPdf':
        return `${list} ${one ? 'is not a PDF' : 'are not PDFs'}.`
    }
  })
}

/** A sentence for a failed upload; `again` says whether trying again can help. */
export function uploadError(e: unknown, kind: 'pdf' | 'image' = 'pdf'): { text: string; again: boolean } {
  if (e instanceof ShrinkError) return { text: e.message, again: e.again }
  const m = e instanceof Error ? e.message : String(e)
  const what = kind === 'image' ? 'picture' : 'PDF'
  if (/connection|Not connected|took too long/i.test(m)) return { text: `The connection to your computer dropped, so this ${what} did not go through.`, again: true }
  if (/Too many uploads/i.test(m)) return { text: 'Your computer is still finishing an earlier upload. Try again in a couple of minutes.', again: true }
  return { text: m || `This ${what} could not be sent.`, again: true }
}

/** Where a task's attachments may be sent: the computer and project they were added in. */
export interface PdfScope {
  computer: string
  project: string
}

export interface PdfState {
  scope: PdfScope | null
  chips: PdfChip[]
  /** The computer has no PDF channels: no button. Remembered for that computer in memory. */
  older: boolean
  setScope: (scope: PdfScope | null) => void
  markOlder: () => void
  /**
   * Adds picked files, and lets go of those it doesn't take. Returns the sentences for the ones left out at once; what
   * else can't go is found when its first bytes were read, and told through `onProblem`.
   */
  add: (files: PdfSource[]) => string[]
  /** Stops an upload, or removes a chip (asking the computer to drop an uploaded one). */
  remove: (key: string) => Promise<void>
  retry: (key: string) => void
  /** Attachment ids of uploaded chips; empty while uploads are running (Send waits). */
  ids: () => string[]
  busy: () => boolean
  /** Send waits: an upload is running, or one failed and has not been retried or removed. */
  blocked: () => boolean
  /** After the task started: the chips are done with. */
  clearSent: (ids: string[]) => void
}

/** How long refused files wait to be told in one sentence. */
const TELL_AFTER_MS = 400

/** The first `length` bytes of a file. Not being able to read it is the phone's trouble, never the connection's. */
async function readFrom(source: PdfSource | undefined, name: string, length: number): Promise<Uint8Array> {
  try {
    if (source) return await source.slice(0, Math.min(length, source.size))
  } catch (e) {
    if (e instanceof Error && e.message) throw new ShrinkError(e.message, true)
  }
  throw new ShrinkError(`${name} could not be read from this phone.`, true)
}

export type PdfStore = UseBoundStore<StoreApi<PdfState>>

export function createPdfStore(deps: PdfDeps): PdfStore {
  /** Bumped when the scope changes: whatever an older upload still does is dropped. */
  let epoch = 0
  let seq = 0
  /** Chips whose upload was stopped by the owner: no more chunks go out for them. */
  const stopped = new Set<string>()
  const sources = new Map<string, PdfSource>()
  /** Pictures made small, until they are uploaded: the only bytes of a picture that are ever sent. */
  const small = new Map<string, Uint8Array>()
  let pumping = false
  let looking = false
  /** Done with a file: uploaded or removed. Not after a failed upload, which can be tried again. */
  const letGo = (key: string): void => {
    sources.get(key)?.release?.()
    sources.delete(key)
    small.delete(key)
  }
  const letGoAll = (): void => {
    for (const key of new Set([...sources.keys(), ...small.keys()])) letGo(key)
  }
  const takesPictures = (): boolean | null => (deps.pictures ? deps.pictures() : false)

  return create<PdfState>((set, get) => {
    const patch = (key: string, p: Partial<PdfChip>): void => set((s) => ({ chips: s.chips.map((c) => (c.key === key ? { ...c, ...p } : c)) }))
    const has = (key: string): boolean => get().chips.some((c) => c.key === key)
    const fail = (key: string, e: unknown, kind?: PdfChip['kind']): void => {
      const { text, again } = uploadError(e, kind)
      if (!again) letGo(key)
      patch(key, { state: 'error', error: text, final: !again })
    }

    /**
     * Finds out what the added files are, in the order they were added, and takes out the ones that can't go. Beside the
     * uploads, so that a wrong file is told at once and not after the ones before it have gone.
     */
    const look = async (): Promise<void> => {
      if (looking) return
      looking = true
      let refused: { name: string; why: Refusal }[] = []
      let mine = epoch
      let timer: ReturnType<typeof setTimeout> | undefined
      const tell = (): void => {
        clearTimeout(timer)
        timer = undefined
        // Another project or computer meanwhile: what was refused there is not told here.
        if (mine === epoch) for (const text of refusalSentences(refused)) deps.onProblem?.(text)
        refused = []
      }
      try {
        for (;;) {
          if (mine !== epoch) tell()
          mine = epoch
          const chip = get().chips.find((c) => c.state === 'queued' && !c.kind)
          if (!chip) break
          const alive = (): boolean => mine === epoch && has(chip.key)
          try {
            const kind = fileKind(await readFrom(sources.get(chip.key), chip.name, HEAD_BYTES))
            if (!alive()) continue
            // Failed ones count too: they may be tried again.
            const count = (k: PdfChip['kind']): number => get().chips.filter((c) => c.kind === k).length
            const why = refusalOf({ size: chip.bytes, kind }, { pdfs: count('pdf'), pictures: count('image') }, takesPictures())
            if (why) {
              // Told together, but without waiting long for a file that is slow to open.
              refused.push({ name: chip.name, why })
              timer ??= setTimeout(tell, TELL_AFTER_MS)
              letGo(chip.key)
              set((s) => ({ chips: s.chips.filter((c) => c.key !== chip.key) }))
              continue
            }
            // A picture gets its last name and size once it is made small.
            patch(chip.key, isPicture(kind) ? { kind: 'image', bytes: 0 } : { kind: 'pdf', name: sendName(chip.name, 'pdf') })
            void pump()
          } catch (e) {
            if (alive()) fail(chip.key, e)
          }
        }
      } finally {
        looking = false
      }
      tell()
    }

    /** Makes a picture small, keeps that, and lets go of the picture itself. False when the chip went away meanwhile. */
    const prepare = async (key: string, alive: () => boolean): Promise<boolean> => {
      const source = sources.get(key)
      if (!source || !deps.shrink) throw new ShrinkError('This picture could not be made ready to send.', false)
      patch(key, { state: 'preparing', error: undefined })
      const whole = await readFrom(source, source.name, source.size)
      if (!alive()) return false
      const made = await deps.shrink(whole)
      if (!alive()) return false
      if (!made.bytes.length || made.bytes.length > MAX_IMAGE_INPUT_BYTES) throw new ShrinkError('This picture is too big to send. Use a smaller one.', false)
      letGo(key)
      small.set(key, made.bytes)
      patch(key, { name: sendName(source.name, made.ext), bytes: made.bytes.length })
      return true
    }

    const upload = async (key: string, mine: number): Promise<void> => {
      const scope = get().scope
      const kind = get().chips.find((c) => c.key === key)?.kind
      if (!scope || !kind) return
      const alive = (): boolean => mine === epoch && !stopped.has(key) && has(key)
      if (kind === 'image' && takesPictures() === false) {
        // Found out after they were added (its app was not connected then): each would be refused the same way, so told once.
        const gone = get().chips.filter((c) => c.kind === 'image' && c.state !== 'ready')
        gone.forEach((c) => letGo(c.key))
        set((s) => ({ chips: s.chips.filter((c) => !gone.includes(c)) }))
        deps.onProblem?.(TOO_OLD_FOR_PICTURES)
        return
      }
      try {
        if (kind === 'image' && !small.has(key) && !(await prepare(key, alive))) return
        const chip = get().chips.find((c) => c.key === key)
        const made = small.get(key)
        const source = sources.get(key)
        // A picture only ever goes from what was made of it.
        const read = kind === 'image' ? made && (async (start: number, end: number) => made.subarray(start, end)) : source?.slice
        if (!chip || !read) throw new Error('')
        patch(key, { state: 'uploading', sent: 0, error: undefined })
        const { uploadId, chunkBytes } = await deps.begin(scope.project, chip.name, chip.bytes)
        for (const c of planChunks(chip.bytes, chunkBytes)) {
          if (!alive()) return
          const bytes = await read(c.start, c.end)
          if (!alive()) return
          await deps.chunk(uploadId, c.index, base64Of(bytes))
          if (!alive()) return
          patch(key, { sent: c.end })
        }
        if (!alive()) return
        const attachment = await deps.end(uploadId)
        if (!alive()) {
          // The computer saved it while the chip was removed or the scope changed: drop that file there too.
          // (The computer only removes files of its open project, so after a project switch this is refused; it drops a phone's unsent files itself then.)
          try {
            void deps.remove(scope.project, attachment.id).catch(() => undefined)
          } catch {
            /* best effort */
          }
          return
        }
        letGo(key)
        patch(key, { state: 'ready', sent: chip.bytes, attachment })
      } catch (e) {
        if (!alive()) return
        if (isUnknownChannel(e)) {
          // A computer older than this app: no PDFs from the phone. Hide the button for it, drop every file that
          // was still to go (each would be refused the same way) and say why, once.
          set((s) => ({ older: true, chips: s.chips.filter((c) => c.state === 'ready') }))
          letGoAll()
          deps.onOlder?.()
          return
        }
        fail(key, e, kind)
      }
    }

    /** One file after another, never two at once: that also keeps it to one open picture at a time. */
    const pump = async (): Promise<void> => {
      if (pumping) return
      pumping = true
      try {
        for (;;) {
          const mine = epoch
          const next = get().chips.find((c) => c.state === 'queued' && c.kind)
          if (!next) return
          await upload(next.key, mine)
        }
      } finally {
        pumping = false
      }
    }

    return {
      scope: null,
      chips: [],
      older: false,

      setScope: (scope) => {
        const cur = get().scope
        if ((!cur && !scope) || (cur && scope && cur.computer === scope.computer && cur.project === scope.project)) return
        epoch++
        stopped.clear()
        letGoAll()
        // Another computer may know PDFs; the chips never go to another project or computer.
        set({ scope, chips: [], older: cur?.computer === scope?.computer ? get().older : false })
      },

      markOlder: () => set({ older: true }),

      add: (files) => {
        const drop = (list: PdfSource[]): void => list.forEach((f) => f.release?.())
        if (!get().scope) {
          drop(files)
          return []
        }
        if (get().older) {
          // Found out meanwhile (e.g. while the file picker was open): not dropped without a word.
          drop(files)
          if (files.length) deps.onOlder?.()
          return []
        }
        const empty = files.filter((f) => !(f.size > 0))
        drop(empty)
        const added: PdfChip[] = files
          .filter((f) => f.size > 0)
          .map((f) => {
            const key = `pdf${++seq}`
            sources.set(key, f)
            return { key, name: f.name, bytes: f.size, sent: 0, state: 'queued' }
          })
        if (added.length) {
          set((s) => ({ chips: [...s.chips, ...added] }))
          void look()
        }
        return empty.map((f) => `${f.name} is empty.`)
      },

      remove: async (key) => {
        const chip = get().chips.find((c) => c.key === key)
        const scope = get().scope
        if (!chip || !scope) return
        if (chip.state === 'ready' && chip.attachment) {
          try {
            await deps.remove(scope.project, chip.attachment.id)
          } catch (e) {
            const m = e instanceof Error ? e.message : String(e)
            if (get().scope === scope) patch(key, { note: `Could not remove it on your computer: ${m}` })
            return
          }
        }
        // An upload in progress just stops sending; the computer drops it when the next one begins, or after its timeout.
        stopped.add(key)
        letGo(key)
        set((s) => ({ chips: s.chips.filter((c) => c.key !== key) }))
      },

      retry: (key) => {
        const chip = get().chips.find((c) => c.key === key)
        if (!chip || chip.state !== 'error' || (!sources.has(key) && !small.has(key))) return
        stopped.delete(key)
        patch(key, { state: 'queued', error: undefined, sent: 0 })
        if (chip.kind) void pump()
        else void look()
      },

      ids: () => (get().busy() ? [] : get().chips.flatMap((c) => (c.state === 'ready' && c.attachment ? [c.attachment.id] : []))),

      busy: () => get().chips.some((c) => c.state !== 'ready' && c.state !== 'error'),

      blocked: () => get().chips.some((c) => c.state !== 'ready'),

      clearSent: (ids) => {
        // Only what went along: a file picked while the task was starting stays for the next message.
        set((s) => ({ chips: s.chips.filter((c) => !c.attachment || !ids.includes(c.attachment.id)) }))
      }
    }
  })
}
