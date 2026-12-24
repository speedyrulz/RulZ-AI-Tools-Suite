import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { create } from 'zustand'
import { isNative, loadPref, savePref } from './native'

// Read aloud: Android's text-to-speech on the phone (the Tts plugin), the browser's speechSynthesis in a desktop browser.

export const SPEECH_RATES = [0.8, 1, 1.25, 1.5] as const
export const DEFAULT_SPEECH_RATE = 1
export const RATE_PREF = 'readAloudRate'
/** Android refuses longer text (TextToSpeech.getMaxSpeechInputLength() is 4000); this is the fallback and the ceiling. */
export const DEFAULT_MAX_CHUNK = 3900

export function parseRate(value: unknown): number {
  return typeof value === 'number' && (SPEECH_RATES as readonly number[]).includes(value) ? value : DEFAULT_SPEECH_RATE
}

export function rateLabel(rate: number): string {
  return `${rate}x`
}

/** Plain text for the voice: the markers the voice would read out (or stumble on) are removed. */
export function stripMarkdown(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/```[^\n]*\n?/g, '')
    .replace(/!?\[([^\]\n]*)\]\([^)\n]*\)/g, '$1')
    .replace(/^[ \t]*(?:[-*_][ \t]*){3,}$/gm, '')
    .replace(/^[ \t]*#{1,6}[ \t]*/gm, '')
    .replace(/^[ \t]*(?:>[ \t]?)+/gm, '')
    .replace(/^[ \t]*[-*+][ \t]+/gm, '')
    .replace(/[*`~]+/g, '')
    // An underscore only counts as a marker at the edge of a word: snake_case stays as it is.
    .replace(/(^|[\s([{"'“”‘’«»„—–…])_+/g, '$1')
    .replace(/_+(?=$|[\s)\]}.,;:!?"'“”‘’«»—–…])/g, '')
    .replace(/[ \t]+/g, ' ')
    .replace(/[ \t]*\n[ \t]*/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}

/** Cuts one over-long piece at spaces (or, with none, anywhere) so that no part is longer than max. */
function hardSplit(piece: string, max: number): string[] {
  const out: string[] = []
  let rest = piece.trim()
  while (rest.length > max) {
    let cut = rest.lastIndexOf(' ', max)
    if (cut < max / 2) cut = max
    out.push(rest.slice(0, cut).trim())
    rest = rest.slice(cut).trim()
  }
  if (rest) out.push(rest)
  return out
}

/** A paragraph that is too long, in pieces of whole sentences, each no longer than max. */
function splitParagraph(paragraph: string, max: number): string[] {
  const sentences = paragraph.match(/[^.!?\u2026]+(?:[.!?\u2026]+["'\u201d\u2019)\]]*\s*|$)/g) ?? [paragraph]
  const out: string[] = []
  let current = ''
  const flush = (): void => {
    if (current.trim()) out.push(current.trim())
    current = ''
  }
  for (const s of sentences) {
    if (s.length > max) {
      flush()
      out.push(...hardSplit(s, max))
    } else if (current.length + s.length > max) {
      flush()
      current = s
    } else {
      current += s
    }
  }
  flush()
  return out
}

/** The pieces to queue, in order: one per paragraph, and a paragraph over max is split at sentence ends. Text must already be plain. */
export function splitIntoChunks(text: string, max: number = DEFAULT_MAX_CHUNK): string[] {
  const limit = Math.max(50, Math.floor(max))
  const out: string[] = []
  for (const paragraph of text.split(/\n\s*\n/)) {
    const p = paragraph.replace(/\s*\n\s*/g, ' ').trim()
    if (!p) continue
    if (p.length <= limit) out.push(p)
    else out.push(...splitParagraph(p, limit))
  }
  return out
}

/** What gets queued for a text: markers removed, then chunks. */
export function prepareSpeech(text: string, max: number = DEFAULT_MAX_CHUNK): string[] {
  return splitIntoChunks(stripMarkdown(text), max)
}

/** The part of the text to read: the selection if there is one, else everything. */
export function textToRead(text: string, start: number, end: number): string {
  const a = Math.max(0, Math.min(start, end))
  const b = Math.min(text.length, Math.max(start, end))
  return b > a && text.slice(a, b).trim() ? text.slice(a, b) : text
}

export const NO_VOICE_MESSAGE = "This phone has no voice for reading aloud. You can add one in Android's settings under Text-to-speech."

// ---- engines ----

interface Callbacks {
  /** Chunk number (from 0, in this call) that has started. */
  onProgress(index: number): void
  onDone(): void
  onError(message: string): void
}

interface Engine {
  available(): Promise<{ ok: boolean; maxLength: number }>
  speak(chunks: string[], rate: number, cb: Callbacks): Promise<boolean>
  stop(): void
}

/** Every event carries the generation of the speak call it belongs to. */
type TtsEvent =
  | { kind: 'progress'; generation?: number; index: number }
  | { kind: 'done'; generation?: number }
  | { kind: 'error'; generation?: number; message: string }

interface TtsPlugin {
  isAvailable(): Promise<{ available: boolean; maxLength?: number }>
  speak(options: { chunks: string[]; rate: number }): Promise<{ generation?: number } | void>
  stop(): Promise<void>
  addListener(event: 'progress', fn: (e: { generation?: number; index: number }) => void): Promise<PluginListenerHandle>
  addListener(event: 'done', fn: (e: { generation?: number }) => void): Promise<PluginListenerHandle>
  addListener(event: 'error', fn: (e: { generation?: number; message?: string }) => void): Promise<PluginListenerHandle>
}

const Tts = registerPlugin<TtsPlugin>('Tts')

function nativeEngine(plugin: TtsPlugin = Tts): Engine {
  /** The reading this engine is delivering events to. `generation` is unknown until speak() has resolved; events that come sooner wait in `pending`. */
  interface Current {
    cb: Callbacks
    generation: number | undefined
    known: boolean
    pending: TtsEvent[]
  }
  let current: Current | null = null
  let listening: Promise<unknown> | null = null
  const deliver = (c: Current, e: TtsEvent): void => {
    if (c.generation !== undefined && e.generation !== c.generation) return
    if (e.kind === 'progress') c.cb.onProgress(e.index)
    else if (e.kind === 'done') c.cb.onDone()
    else c.cb.onError(e.message)
  }
  const receive = (e: TtsEvent): void => {
    const c = current
    if (!c) return
    if (!c.known) c.pending.push(e)
    else deliver(c, e)
  }
  const listen = (): Promise<unknown> =>
    (listening ??= Promise.all([
      plugin.addListener('progress', (e) => receive({ kind: 'progress', generation: e.generation, index: e.index })),
      plugin.addListener('done', (e) => receive({ kind: 'done', generation: e?.generation })),
      plugin.addListener('error', (e) => receive({ kind: 'error', generation: e?.generation, message: e?.message || 'The voice stopped.' }))
    ]))
  return {
    async available() {
      try {
        const r = await plugin.isAvailable()
        return { ok: !!r.available, maxLength: r.maxLength && r.maxLength > 0 ? r.maxLength : DEFAULT_MAX_CHUNK }
      } catch {
        return { ok: false, maxLength: DEFAULT_MAX_CHUNK }
      }
    },
    async speak(chunks, rate, cb) {
      // The reading is this engine's current one before anything is awaited, so a stop() from now on ends it.
      const mine: Current = { cb, generation: undefined, known: false, pending: [] }
      current = mine
      try {
        await listen()
      } catch {
        if (current === mine) current = null
        return false
      }
      // Stopped (or replaced) while the listeners were being added: the voice is never asked to speak.
      if (current !== mine) return true
      try {
        const r = await plugin.speak({ chunks, rate })
        if (current !== mine) return true // stopped or replaced while the call was in flight
        mine.generation = r && typeof r.generation === 'number' ? r.generation : undefined
        mine.known = true
        const held = mine.pending
        mine.pending = []
        // Replay what arrived early; a callback may end this reading, so check each time.
        for (const e of held) {
          if (current !== mine) break
          deliver(mine, e)
        }
        return true
      } catch {
        if (current === mine) current = null
        return false
      }
    },
    stop() {
      current = null
      void plugin.stop().catch(() => undefined)
    }
  }
}

/** A phone voice engine on a pretend plugin (tests only). */
export function createNativeEngineForTests(plugin: TtsPlugin): Engine {
  return nativeEngine(plugin)
}

function webEngine(): Engine {
  const synth = (): SpeechSynthesis | undefined => (typeof window !== 'undefined' ? window.speechSynthesis : undefined)
  return {
    async available() {
      return { ok: !!synth() && typeof SpeechSynthesisUtterance !== 'undefined', maxLength: DEFAULT_MAX_CHUNK }
    },
    async speak(chunks, rate, cb) {
      const s = synth()
      if (!s) return false
      s.cancel()
      let live = true
      chunks.forEach((chunk, i) => {
        const u = new SpeechSynthesisUtterance(chunk)
        u.rate = rate
        u.onstart = () => live && cb.onProgress(i)
        u.onend = () => live && i === chunks.length - 1 && cb.onDone()
        u.onerror = (e) => {
          // cancel() makes the queued ones fail with these two; that is a stop, not a problem.
          if (!live || e.error === 'canceled' || e.error === 'interrupted') return
          // A real failure ends the whole reading: the rest of the queue must not go on playing.
          live = false
          s.cancel()
          cb.onError(String(e.error))
        }
        s.speak(u)
      })
      stopWeb = () => {
        live = false
        s.cancel()
      }
      return true
    },
    stop() {
      stopWeb?.()
      stopWeb = null
    }
  }
}
let stopWeb: (() => void) | null = null

let engine: Engine | null = null
const getEngine = (): Engine => (engine ??= isNative ? nativeEngine() : webEngine())

/** Replaces the voice engine (tests only). */
export function setSpeechEngineForTests(e: Engine | null): void {
  engine = e
}
export type { Engine as SpeechEngine, Callbacks as SpeechCallbacks }

// ---- the one reading in progress ----

interface SpeechState {
  reading: boolean
  rate: number
}
export const useSpeech = create<SpeechState>(() => ({ reading: false, rate: DEFAULT_SPEECH_RATE }))

let session = 0
let queued: string[] = []
/** The chunk being read, counted from the start of `queued`. */
let position = 0

function finish(): void {
  session++
  queued = []
  position = 0
  useSpeech.setState({ reading: false })
}

/** Stops reading now. Safe to call when nothing is being read. */
export function stopReading(): void {
  finish()
  if (engine) engine.stop()
}

export type StartResult = 'started' | 'no-voice' | 'nothing'

async function run(chunks: string[], base: number, rate: number, mine: number): Promise<boolean> {
  return await getEngine().speak(chunks.slice(base), rate, {
    onProgress: (i) => {
      if (mine === session) position = base + i
    },
    onDone: () => {
      if (mine === session) finish()
    },
    onError: (message) => {
      if (mine !== session) return
      finish()
      errorHandler?.(message)
    }
  })
}
let errorHandler: ((message: string) => void) | null = null
/** Called when the voice fails while reading (the bar then goes away). */
export function onReadingError(fn: ((message: string) => void) | null): void {
  errorHandler = fn
}

/** Starts reading `text` (markdown allowed), replacing any reading in progress. The text is read as it is now, whatever happens to the scene after. */
export async function startReading(text: string): Promise<StartResult> {
  stopReading()
  const mine = session
  const e = getEngine()
  const avail = await e.available()
  if (mine !== session) return 'started'
  if (!avail.ok) return 'no-voice'
  const chunks = prepareSpeech(text, Math.min(avail.maxLength - 100, DEFAULT_MAX_CHUNK))
  if (chunks.length === 0) return 'nothing'
  queued = chunks
  position = 0
  useSpeech.setState({ reading: true })
  const ok = await run(chunks, 0, useSpeech.getState().rate, mine)
  if (mine !== session) return 'started'
  if (!ok) {
    finish()
    return 'no-voice'
  }
  return 'started'
}

/** Changes the speed (kept in Preferences); reading in progress goes on from the piece it is in at the new speed. */
export async function setReadingRate(rate: number): Promise<void> {
  const r = parseRate(rate)
  useSpeech.setState({ rate: r })
  void savePref(RATE_PREF, r)
  if (!useSpeech.getState().reading) return
  const chunks = queued
  const from = Math.min(position, chunks.length - 1)
  const mine = ++session
  getEngine().stop()
  const ok = await run(chunks, from, r, mine)
  if (!ok && mine === session) finish()
}

/** Loads the kept speed. */
export async function loadReadingRate(): Promise<void> {
  useSpeech.setState({ rate: parseRate(await loadPref<unknown>(RATE_PREF, DEFAULT_SPEECH_RATE)) })
}
