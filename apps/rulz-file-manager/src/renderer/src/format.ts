// Text for sizes, dates and types, as Windows File Explorer words them.
import { extensionOf } from './filekind'

const UNITS = ['KB', 'MB', 'GB', 'TB'] as const

/** The Size column: always in KB, rounded up, as Explorer does ("1,234 KB"). */
export function formatSizeColumn(bytes: number | null, locale?: string): string {
  if (bytes === null) return ''
  return `${Math.ceil(bytes / 1024).toLocaleString(locale)} KB`
}

/** A size in words for the status bar: three significant digits ("1.5 MB", "12.3 MB", "123 MB"). */
export function formatSize(bytes: number, locale?: string): string {
  if (bytes < 1024) return `${bytes.toLocaleString(locale)} ${bytes === 1 ? 'byte' : 'bytes'}`
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < UNITS.length - 1) {
    value /= 1024
    unit++
  }
  const digits = value < 10 ? 2 : value < 100 ? 1 : 0
  // 1023.9 KB must not be shown as "1,024 KB": the rounding is done first, the unit is bumped when it reaches 1024.
  let rounded = Number(value.toFixed(digits))
  if (rounded >= 1024 && unit < UNITS.length - 1) {
    rounded = 1
    unit++
  }
  return `${rounded.toLocaleString(locale, { minimumFractionDigits: 0, maximumFractionDigits: digits })} ${UNITS[unit]}`
}

// Kept: toLocaleString makes a new one for every call, which costs far more than the text, and the list asks for every row it draws.
const SHORT = { dateStyle: 'short', timeStyle: 'short' } as const
const DATE = new Intl.DateTimeFormat(undefined, SHORT)

export function formatDate(ms: number | null, locale?: string): string {
  if (ms === null || !Number.isFinite(ms)) return ''
  return (locale === undefined ? DATE : new Intl.DateTimeFormat(locale, SHORT)).format(ms)
}

export function formatCount(n: number, locale?: string): string {
  return `${n.toLocaleString(locale)} ${n === 1 ? 'item' : 'items'}`
}

export function formatPercent(done: number, total: number | null): number | null {
  if (total === null || total <= 0) return null
  return Math.max(0, Math.min(100, Math.floor((done / total) * 100)))
}

const TYPE_NAMES: Record<string, string> = {
  txt: 'Text document',
  md: 'Markdown file',
  pdf: 'PDF document',
  doc: 'Word document',
  docx: 'Word document',
  xls: 'Excel worksheet',
  xlsx: 'Excel worksheet',
  ppt: 'PowerPoint presentation',
  pptx: 'PowerPoint presentation',
  zip: 'Compressed (zipped) folder',
  exe: 'Application',
  dll: 'Application extension',
  msi: 'Windows Installer package',
  lnk: 'Shortcut',
  jpg: 'JPEG image',
  jpeg: 'JPEG image',
  png: 'PNG image',
  gif: 'GIF image',
  bmp: 'Bitmap image',
  webp: 'WebP image',
  svg: 'SVG image',
  mp3: 'MP3 audio',
  wav: 'WAV audio',
  flac: 'FLAC audio',
  mp4: 'MP4 video',
  mkv: 'MKV video',
  mov: 'QuickTime video',
  avi: 'AVI video',
  webm: 'WebM video',
  json: 'JSON file',
  js: 'JavaScript file',
  ts: 'TypeScript file',
  py: 'Python file',
  html: 'HTML document',
  css: 'CSS file',
  bat: 'Windows batch file',
  ps1: 'PowerShell script',
  safetensors: 'Safetensors model',
  gguf: 'GGUF model',
  ckpt: 'Checkpoint model',
  pt: 'PyTorch model',
  pth: 'PyTorch model'
}

export function typeName(entry: { name: string; isFolder: boolean }): string {
  if (entry.isFolder) return 'File folder'
  const ext = extensionOf(entry.name)
  if (ext === '') return 'File'
  return TYPE_NAMES[ext] ?? `${ext.toUpperCase()} file`
}

/** Splits a name into the part to edit first and its extension (".png"). Folders have none. */
export function splitName(name: string, isFolder: boolean): { base: string; ext: string } {
  if (isFolder) return { base: name, ext: '' }
  const dot = name.lastIndexOf('.')
  if (dot <= 0 || dot === name.length - 1) return { base: name, ext: '' }
  return { base: name.slice(0, dot), ext: name.slice(dot) }
}

export function displayName(entry: { name: string; isFolder: boolean }, showExtensions: boolean): string {
  return showExtensions ? entry.name : splitName(entry.name, entry.isFolder).base
}
