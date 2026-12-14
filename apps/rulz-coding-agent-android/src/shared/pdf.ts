export const MAX_PDF_ATTACH_BYTES = 50 * 1024 * 1024

/** An attachment of a message: a PDF (no `kind`), a picture the owner attached ('image'), or a page screenshot the agent took ('screenshot'). */
export interface PdfAttachment {
  id: string
  name: string
  /** Pages of a PDF; 0 for a picture (older app versions and the older phone app show "0 pages" for those). */
  pages: number
  bytes: number
  /** Missing for a PDF. Pictures are stored already scaled down and re-encoded (see IMAGE_MAX_SIDE). */
  kind?: 'image' | 'screenshot'
  /** Pixels of a picture, as stored. */
  width?: number
  height?: number
  /** What a picture is stored as. */
  mime?: 'image/png' | 'image/jpeg'
}

/** True for a picture the owner attached. */
export const isImageAttachment = (a: Pick<PdfAttachment, 'kind'>): boolean => a.kind === 'image'

/** At most this many pictures go with one message. */
export const MAX_IMAGES_PER_MESSAGE = 4
/** A picture is read from a file of up to this size (PNG, JPEG or WebP). */
export const MAX_IMAGE_INPUT_BYTES = 10 * 1024 * 1024
/** A picture bigger than this many pixels is refused before it is opened (a small file can hold a huge picture). */
export const MAX_IMAGE_PIXELS = 100_000_000
/** Pictures the owner attaches are scaled down to at most this many pixels on the long side. */
export const IMAGE_MAX_SIDE = 1536
/** Page screenshots are scaled down to at most this many pixels on the long side. */
export const SCREENSHOT_MAX_SIDE = 1280
/** What one picture counts for in the context estimate (the server's own count then corrects it). */
export const IMAGE_TOKENS = 1000
/** The most page screenshots one model step can bring back. */
export const MAX_SCREENSHOTS_PER_STEP = 3
/** What the owner is told when a picture goes to a model that cannot see pictures. */
export const NO_VISION_SENTENCE = "The model in use can't see images. In RulZ LLM Suite, load a model that has a vision projector (mmproj)."

/** At most this many PDFs go with one message. */
export const MAX_PDFS_PER_MESSAGE = 10
/** The system prompt lists this many of the project's attached PDFs (the newest). */
export const MAX_PDFS_IN_PROMPT = 20
/** An attachment id: 16 lowercase hex digits and nothing else. */
export const PDF_ID = /^[0-9a-f]{16}$/

/** What the conversation shows for a message of PDFs without text. */
export const attachedLabel = (count: number): string => `Attached ${count} PDF${count === 1 ? '' : 's'}`

/** The same for a message with PDFs and/or pictures: "Attached 2 PDFs", "Attached 1 image", "Attached 2 PDFs and 1 image". */
export function attachedLabelOf(list: Pick<PdfAttachment, 'kind'>[]): string {
  const images = list.filter(isImageAttachment).length
  const pdfs = list.filter((a) => !a.kind).length
  if (!images) return attachedLabel(pdfs)
  const pics = `${images} image${images === 1 ? '' : 's'}`
  return pdfs ? `Attached ${pdfs} PDF${pdfs === 1 ? '' : 's'} and ${pics}` : `Attached ${pics}`
}
