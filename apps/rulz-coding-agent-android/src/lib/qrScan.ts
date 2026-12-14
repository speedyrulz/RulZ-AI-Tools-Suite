import { parsePairingLink, type Computer } from './computers'

/** How often a camera frame is decoded. A few times a second is plenty for a QR code and keeps the phone cool. */
export const SCAN_INTERVAL_MS = 250
/** Frames are shrunk to this width before decoding: smaller is faster and QR codes survive it. */
export const SCAN_MAX_WIDTH = 640

export const NOT_A_PAIRING_LINK = 'That isn’t a pairing link'

export type ScanResult = { kind: 'pair'; computer: Omit<Computer, 'id'> } | { kind: 'other' }

/** What a decoded QR code means: a pairing link to pair with, or something else to ignore (and say so). */
export function interpretScan(text: string): ScanResult {
  const computer = parsePairingLink(text)
  return computer ? { kind: 'pair', computer } : { kind: 'other' }
}

/** True when enough time has passed since the last decode (`last` is null before the first one). */
export function shouldDecode(now: number, last: number | null, interval = SCAN_INTERVAL_MS): boolean {
  return last === null || now - last >= interval
}

/** The canvas size for a video frame: at most `SCAN_MAX_WIDTH` wide, same shape, whole pixels, never zero. */
export function frameSize(videoWidth: number, videoHeight: number, maxWidth = SCAN_MAX_WIDTH): { width: number; height: number } {
  if (!(videoWidth > 0) || !(videoHeight > 0)) return { width: 0, height: 0 }
  const scale = Math.min(1, maxWidth / videoWidth)
  return { width: Math.max(1, Math.round(videoWidth * scale)), height: Math.max(1, Math.round(videoHeight * scale)) }
}

/** The words for a camera that would not start. */
export function cameraProblem(err: unknown): string {
  const name = err instanceof Error ? err.name : typeof err === 'object' && err && 'name' in err ? String((err as { name: unknown }).name) : ''
  if (name === 'NotFoundError' || name === 'OverconstrainedError' || name === 'DevicesNotFoundError') return 'No camera found. Paste the link below instead.'
  if (name === 'NotReadableError' || name === 'AbortError') return 'The camera is busy in another app. Close it and try again, or paste the link below.'
  if (name === 'NotAllowedError' || name === 'SecurityError' || name === 'PermissionDeniedError') return 'Camera access is off. Allow it in Android settings, or paste the link below.'
  return 'The camera could not start. Paste the link below instead.'
}
