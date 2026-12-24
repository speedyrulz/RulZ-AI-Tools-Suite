import { App } from '@capacitor/app'
import { registerPlugin, type PluginListenerHandle } from '@capacitor/core'
import { create } from 'zustand'
import { isNative, loadPref, savePref } from './native'
import { DEFAULT_MAX_CHUNK, DEFAULT_SPEECH_RATE, parseRate, sectionParagraphs, type ReadingKind, type ReadingSection } from './speechRules'

export * from './speechRules'

// Read aloud: Android's text-to-speech on the phone (the Tts plugin), the browser's speechSynthesis in a desktop browser.
// One reading at a time: a list of sections, read paragraph by paragraph. Nothing is saved (but the speed) or sent.

export const RATE_PREF = 'readAloudRate'

export const NO_VOICE_MESSAGE = "This phone has no voice for reading aloud. You can add one in Android's settings under Text-to-speech."

// ---- engines ----

interface Callbacks {
  /** Chunk number (from 0, in this call) that has started. */
  onProgress(index: number): void
  onDone(): void
  onError(message: string): void
  /** The phone silenced the voice (audio focus lost, a call, the app stopped): the reading pauses. */
  onInterrupted?(): void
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
  | { kind: 'interrupted'; generation?: number }
  | { kind: 'error'; generation?: number; message: string }

interface TtsPlugin {
  isAvailable(): Promise<{ available: boolean; maxLength?: number }>
  speak(options: { chunks: string[]; rate: number }): Promise<{ generation?: number } | void>
  stop(): Promise<void>
  addListener(event: 'progress', fn: (e: { generation?: number; index: number }) => void): Promise<PluginListenerHandle>
  addListener(event: 'done' | 'interrupted', fn: (e: { generation?: number }) => void): Promise<PluginListenerHandle>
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
    else if (e.kind === 'interrupted') c.cb.onInterrupted?.()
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
      plugin.addListener('interrupted', (e) => receive({ kind: 'interrupted', generation: e?.generation })),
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
//
// startSession(sections) or startReading(text) replaces it; appendSections() adds to it; pauseReading(),
// resumeReading(), stopReading(), next/previousParagraph(), next/previousSection() and setReadingRate() drive it.
// Screens watch useSpeech.

export type ReadingStatus = 'idle' | 'loading' | 'playing' | 'paused'

interface SpeechState {
  /** A reading is in progress (loading, playing or paused). */
  reading: boolean
  status: ReadingStatus
  rate: number
  /** The `key` the reading was started with. */
  key: string | null
  /** What is read, known from the start on, also while the voice is still being found. */
  kind: ReadingKind | null
  /** The section the reading is at; `index` counts from 0. */
  section: { id: string; label: string; kind: ReadingKind; index: number } | null
  sectionCount: number
  sectionIds: string[]
  /** Labels of the sections that could not be loaded. Kept after the reading ends, until the next one starts. */
  skipped: string[]
}
const IDLE = { reading: false, status: 'idle', key: null, kind: null, section: null, sectionCount: 0, sectionIds: [] } satisfies Partial<SpeechState>
export const useSpeech = create<SpeechState>(() => ({ ...IDLE, rate: DEFAULT_SPEECH_RATE, skipped: [] }))

interface Entry {
  section: ReadingSection
  /** Set once loaded. */
  paragraphs?: string[][]
  loading?: Promise<string[][]>
  failed?: boolean
}
interface Session {
  key: string | null
  entries: Entry[]
  /** Section, paragraph and piece of the paragraph being read (or to be read). */
  at: { s: number; p: number; c: number }
  max: number
  /** The voice was found: the reading can be moved in. */
  ready: boolean
  paused: boolean
  /** The voice has the current queue. */
  speaking: boolean
  /** The voice has been started at least once. */
  spoke: boolean
}

/** "The last paragraph", before the section is loaded. */
const LAST = Number.MAX_SAFE_INTEGER

let session: Session | null = null
/** Which queue of the voice (or which search for the next one) is current; callbacks of older ones do nothing. */
let token = 0
let away = false

let errorHandler: ((message: string) => void) | null = null
/** Called when the voice fails while reading (the bar then goes away). */
export function onReadingError(fn: ((message: string) => void) | null): void {
  errorHandler = fn
}

function finish(): void {
  token++
  session = null
  useSpeech.setState(IDLE)
}

/** Ends the reading now and forgets the place. Safe to call when nothing is being read. */
export function stopReading(): void {
  finish()
  if (engine) engine.stop()
}

/** Silences the voice if it has a queue; its later events are ignored. */
function halt(s: Session): void {
  if (!s.speaking) return
  s.speaking = false
  token++
  engine?.stop()
}

export type StartResult = 'started' | 'no-voice' | 'nothing'

function load(entry: Entry, max: number): string[][] | Promise<string[][]> {
  if (entry.paragraphs) return entry.paragraphs
  const { title, text } = entry.section
  if (typeof text === 'string') return (entry.paragraphs = sectionParagraphs(title, text, max))
  // A failure is not kept here, so a section that failed ahead of time is tried again when it is reached.
  if (entry.loading) return entry.loading
  const mine: Promise<string[][]> = text().then(
    (t) => {
      const paragraphs = sectionParagraphs(title, t, max)
      // (Not kept when the text changed meanwhile, see forgetText.)
      if (entry.loading === mine) entry.paragraphs = paragraphs
      return paragraphs
    },
    (e: unknown) => {
      if (entry.loading === mine) entry.loading = undefined
      throw e
    }
  )
  return (entry.loading = mine)
}

/** The text of a section changed: it is asked for again when the reading comes to it. The one being read goes on. */
export function forgetText(id: string): void {
  const s = session
  const index = s ? s.entries.findIndex((e) => e.section.id === id) : -1
  if (!s || index < 0 || index === s.at.s) return
  s.entries[index].paragraphs = undefined
  s.entries[index].loading = undefined
}

/** Loads the section after the current one, so that there is no wait between the two. */
function loadAhead(s: Session): void {
  const next = s.entries[s.at.s + 1]
  if (!next || next.failed || typeof next.section.text === 'string') return
  void Promise.resolve(load(next, s.max)).catch(() => undefined)
}

function publish(s: Session, status: ReadingStatus): void {
  const index = Math.min(s.at.s, s.entries.length - 1)
  const { id, label, kind } = s.entries[index].section
  useSpeech.setState({ reading: true, status, key: s.key, section: { id, label, kind, index }, sectionCount: s.entries.length, sectionIds: s.entries.map((e) => e.section.id) })
}

/**
 * Finds the paragraph at (or, going by `dir`, next to) the current place, loading what is needed, and reads on from it
 * unless paused. `from`: where a skip started, to stay there when a paused reading has nothing further.
 */
async function go(s: Session, dir: 1 | -1 = 1, from?: Session['at']): Promise<StartResult> {
  const mine = ++token
  let paragraphs: string[][]
  for (;;) {
    if (s.at.s < 0) {
      s.at = { s: 0, p: 0, c: 0 }
      dir = 1
    }
    const entry = s.entries[s.at.s]
    if (!entry) {
      if (from && s.paused) {
        s.at = from
        from = undefined
        continue
      }
      finish()
      return 'nothing'
    }
    if (!entry.failed) {
      try {
        const loaded = load(entry, s.max)
        if (Array.isArray(loaded)) paragraphs = loaded
        else {
          publish(s, s.paused ? 'paused' : 'loading')
          paragraphs = await loaded
          if (mine !== token) return 'started'
        }
        if (s.at.p >= LAST / 2 && paragraphs.length) s.at.p = paragraphs.length - 1
        if (s.at.p < paragraphs.length) break
      } catch {
        if (mine !== token) return 'started'
        entry.failed = true
        useSpeech.setState((st) => ({ skipped: [...st.skipped, entry.section.label] }))
      }
    }
    // Nothing (more) to read in this section: on to the neighbour.
    s.at = { s: s.at.s + dir, p: dir === 1 ? 0 : s.at.p === 0 ? 0 : LAST, c: 0 }
  }
  if (s.paused) {
    publish(s, 'paused')
    return 'started'
  }
  const chunks: string[] = []
  const places: { p: number; c: number }[] = []
  for (let p = s.at.p; p < paragraphs.length; p++) {
    for (let c = p === s.at.p ? s.at.c : 0; c < paragraphs[p].length; c++) {
      chunks.push(paragraphs[p][c])
      places.push({ p, c })
    }
  }
  const index = s.at.s
  publish(s, 'playing')
  loadAhead(s)
  s.speaking = true
  const ok = await getEngine().speak(chunks, useSpeech.getState().rate, {
    onProgress: (i) => {
      if (mine === token && places[i]) s.at = { s: index, ...places[i] }
    },
    onDone: () => {
      if (mine !== token) return
      s.speaking = false
      s.at = { s: index + 1, p: 0, c: 0 }
      void go(s)
    },
    onError: (message) => {
      if (mine !== token) return
      finish()
      errorHandler?.(message)
    },
    onInterrupted: () => {
      if (mine === token) pauseReading()
    }
  })
  if (mine !== token) return 'started'
  if (!ok) {
    finish()
    if (s.spoke) errorHandler?.('The voice stopped.')
    return 'no-voice'
  }
  s.spoke = true
  return 'started'
}

/**
 * Starts a reading, replacing any in progress. `startAt`: the id of the section to begin with. `key`: names the reading
 * for appendSections. While the app is in the background it starts paused. 'nothing': no section had text to read
 * (see `skipped` for the ones that could not be loaded).
 */
export async function startSession(sections: ReadingSection[], options: { key?: string; startAt?: string } = {}): Promise<StartResult> {
  stopReading()
  useSpeech.setState({ skipped: [], kind: sections[0]?.kind ?? null })
  const first = Math.max(0, sections.findIndex((x) => x.id === options.startAt))
  const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden'
  const s: Session = { key: options.key ?? null, entries: sections.map((section) => ({ section })), at: { s: first, p: 0, c: 0 }, max: DEFAULT_MAX_CHUNK, ready: false, paused: away || hidden, speaking: false, spoke: false }
  session = s
  const avail = await getEngine().available()
  if (session !== s) return 'started'
  if (!avail.ok) {
    finish()
    return 'no-voice'
  }
  s.max = Math.min(avail.maxLength - 100, DEFAULT_MAX_CHUNK)
  s.ready = true
  return go(s)
}

/** Starts reading `text` (markdown allowed) as it is now, whatever happens to its source after. */
export function startReading(text: string, about: { id?: string; label?: string; kind?: ReadingKind } = {}): Promise<StartResult> {
  return startSession([{ id: about.id ?? 'text', label: about.label ?? 'Reading aloud', text, kind: about.kind ?? 'other' }])
}

/**
 * Adds sections to the end of the reading started with `key`, playing or paused. False when there is none any more (it
 * ended, was stopped or replaced): the caller then starts a new one, or not. Ids already in the reading are left out.
 */
export function appendSections(key: string, sections: ReadingSection[]): boolean {
  const s = session
  if (!s || s.key !== key) return false
  for (const section of sections) if (!s.entries.some((e) => e.section.id === section.id)) s.entries.push({ section })
  if (useSpeech.getState().reading) {
    useSpeech.setState({ sectionCount: s.entries.length, sectionIds: s.entries.map((e) => e.section.id) })
    if (s.speaking) loadAhead(s)
  }
  return true
}

/** Silences the voice and keeps the place. */
export function pauseReading(): void {
  const s = session
  if (!s || s.paused) return
  s.paused = true
  s.at.c = 0
  halt(s)
  if (useSpeech.getState().reading) publish(s, 'paused')
}

/** Goes on from the start of the paragraph the reading was paused in. */
export async function resumeReading(): Promise<void> {
  const s = session
  if (!s || !s.paused) return
  s.paused = false
  if (s.ready) await go(s)
}

async function skip(to: (at: Session['at']) => { s: number; p: number }, dir: 1 | -1): Promise<void> {
  const s = session
  if (!s || !s.ready) return
  const from = { ...s.at, c: 0 }
  const next = to(s.at)
  halt(s)
  s.at = { ...next, c: 0 }
  await go(s, dir, dir === 1 ? from : undefined)
}

export const nextParagraph = (): Promise<void> => skip((at) => ({ s: at.s, p: at.p + 1 }), 1)
export const previousParagraph = (): Promise<void> => skip((at) => (at.p > 0 ? { s: at.s, p: at.p - 1 } : at.s > 0 ? { s: at.s - 1, p: LAST } : { s: 0, p: 0 }), -1)
/** Does nothing in the last section. */
export const nextSection = async (): Promise<void> => {
  if (session && session.at.s < session.entries.length - 1) await skip((at) => ({ s: at.s + 1, p: 0 }), 1)
}
export const previousSection = (): Promise<void> => skip((at) => ({ s: Math.max(0, at.s - 1), p: 0 }), -1)

/** Changes the speed (kept in Preferences). Playing goes on from the piece it is in; paused stays paused. */
export async function setReadingRate(rate: number): Promise<void> {
  const r = parseRate(rate)
  useSpeech.setState({ rate: r })
  void savePref(RATE_PREF, r)
  const s = session
  if (!s || !s.speaking) return
  halt(s)
  await go(s)
}

/** Loads the kept speed. */
export async function loadReadingRate(): Promise<void> {
  useSpeech.setState({ rate: parseRate(await loadPref<unknown>(RATE_PREF, DEFAULT_SPEECH_RATE)) })
}

/**
 * Switching apps or locking the phone pauses; coming back never starts the voice again. Call once, at the app's start.
 * Returns what takes the listeners away (tests).
 */
export function listenForLeaving(): () => void {
  const set = (gone: boolean): void => {
    away = gone
    if (gone) pauseReading()
  }
  const onVisibility = (): void => set(document.visibilityState === 'hidden')
  document.addEventListener('visibilitychange', onVisibility)
  const handle = isNative ? App.addListener('appStateChange', ({ isActive }) => set(!isActive)) : null
  return () => {
    away = false
    document.removeEventListener('visibilitychange', onVisibility)
    void handle?.then((x) => x.remove())
  }
}
