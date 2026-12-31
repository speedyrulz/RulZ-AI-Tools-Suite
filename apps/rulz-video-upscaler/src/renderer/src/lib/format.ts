// Numbers as people read them. Sizes count in thousands, as the model pages do.

const plain = (n: number, digits: number): string => n.toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: digits })

export function bytesText(bytes: number): string {
  const units = ['bytes', 'KB', 'MB', 'GB', 'TB']
  let value = Math.max(0, bytes)
  let unit = 0
  while (value >= 999.5 && unit < units.length - 1) {
    value /= 1000
    unit++
  }
  if (unit === 0) return `${Math.round(value)} ${value === 1 ? 'byte' : 'bytes'}`
  return `${plain(value, value < 100 ? 1 : 0)} ${units[unit]}`
}

/** "12.3 of 19.5 GB", with the unit once when both have the same one. */
export function bytesOf(done: number, total: number | null): string {
  if (total === null) return bytesText(done)
  const [a, unitA] = bytesText(done).split(' ')
  const [b, unitB] = bytesText(total).split(' ')
  return unitA === unitB ? `${a} of ${b} ${unitB}` : `${a} ${unitA} of ${b} ${unitB}`
}

export const speedText = (bytesPerSecond: number): string => `${bytesText(bytesPerSecond)} per second`

/** "83.4 s", "5 min", "1 h 5 min": how long something took. */
export function tookText(seconds: number): string {
  const s = Math.max(0, seconds)
  if (s < 1) return 'less than a second'
  if (s < 59.5) return `${Math.round(s)} s`
  const minutes = Math.round(s / 60)
  if (minutes < 60) return `${minutes} min`
  const rest = minutes % 60
  return rest === 0 ? `${Math.floor(minutes / 60)} h` : `${Math.floor(minutes / 60)} h ${rest} min`
}

/** "about 3 minutes left". A guess is never told to the second. */
export function leftText(seconds: number): string {
  if (seconds < 45) return 'less than a minute left'
  const minutes = Math.max(1, Math.round(seconds / 60))
  if (minutes < 60) return `about ${minutes} ${minutes === 1 ? 'minute' : 'minutes'} left`
  const hours = Math.floor(minutes / 60)
  const rest = Math.round((minutes % 60) / 5) * 5
  if (rest === 60) return `about ${hours + 1} hours left`
  return `about ${hours} ${hours === 1 ? 'hour' : 'hours'}${rest > 0 ? ` ${rest} minutes` : ''} left`
}

/** Length of a shot: "5.0 s", or "1:23" from a minute on. */
export function lengthText(seconds: number): string {
  if (seconds < 59.95) return `${seconds.toFixed(1)} s`
  const s = Math.round(seconds)
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}` : `${m}:${String(s % 60).padStart(2, '0')}`
}

/** Time of a frame: "0:03.42". */
export function timeText(seconds: number): string {
  const all = Math.max(0, Math.floor((Number.isFinite(seconds) ? seconds : 0) * 100 + 1e-6))
  const s = Math.floor(all / 100)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}.${String(all % 100).padStart(2, '0')}`
}

export const fpsText = (fps: number): string => `${plain(fps, 2)} fps`

export const sizeText = (size: { width: number; height: number }): string => `${size.width} x ${size.height}`

export const countText = (n: number, one: string, many = `${one}s`): string => `${n} ${n === 1 ? one : many}`

/** "Dec 30, 2026, 2:05 PM" */
export const dateText = (ms: number, timeZone?: string): string =>
  new Date(ms).toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short', timeZone }).replace(/[\u202f\u00a0]/g, ' ')

/** Name of a file without its folder and ending. */
export const stem = (name: string): string => name.replace(/^.*[\\/]/, '').replace(/\.[^.]+$/, '')
