import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const prefs: Record<string, unknown> = {}
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (key in prefs ? prefs[key] : fallback),
  savePref: async (key: string, value: unknown) => {
    prefs[key] = value
    return true
  }
}))

import {
  createNativeEngineForTests,
  DEFAULT_MAX_CHUNK,
  loadReadingRate,
  onReadingError,
  parseRate,
  prepareSpeech,
  setReadingRate,
  setSpeechEngineForTests,
  splitIntoChunks,
  SPEECH_RATES,
  startReading,
  stopReading,
  stripMarkdown,
  textToRead,
  useSpeech,
  type SpeechCallbacks,
  type SpeechEngine
} from '../src/lib/speech'

describe('markdown stripping', () => {
  it('removes headings, quotes, emphasis, list markers and rules', () => {
    const md = '# Chapter one\n\n> She *whispered* **softly** and _waited_.\n\n- first\n* second\n\n---\n\n* * *\n\nThe end.'
    expect(stripMarkdown(md)).toBe('Chapter one\n\nShe whispered softly and waited.\n\nfirst\nsecond\n\nThe end.')
  })
  it('keeps the words of links and leaves underscores inside words alone', () => {
    expect(stripMarkdown('See [the map](http://x.y/z) and snake_case_name, then _this_.')).toBe('See the map and snake_case_name, then this.')
  })
  it('handles Windows line endings', () => {
    expect(stripMarkdown('# A\r\n\r\nB')).toBe('A\n\nB')
  })
})

describe('chunking', () => {
  it('makes one chunk per paragraph', () => {
    expect(splitIntoChunks('One line\nstill one.\n\nSecond.\n\n\nThird.')).toEqual(['One line still one.', 'Second.', 'Third.'])
  })
  it('splits a long paragraph at sentence ends, never over the limit', () => {
    const sentence = 'This is a sentence of moderate length. '
    const para = sentence.repeat(60).trim()
    const chunks = splitIntoChunks(para, 500)
    expect(chunks.length).toBeGreaterThan(3)
    for (const c of chunks) {
      expect(c.length).toBeLessThanOrEqual(500)
      expect(c.endsWith('.')).toBe(true)
    }
    expect(chunks.join(' ')).toBe(para)
  })
  it('cuts a sentence longer than the limit at spaces, and a word longer than that anywhere', () => {
    const long = 'word '.repeat(300).trim()
    for (const c of splitIntoChunks(long, 200)) expect(c.length).toBeLessThanOrEqual(200)
    const blob = 'x'.repeat(1000)
    const parts = splitIntoChunks(blob, 300)
    expect(parts.join('')).toBe(blob)
    for (const c of parts) expect(c.length).toBeLessThanOrEqual(300)
  })
  it('keeps the order and the text of a long scene under Android\'s limit', () => {
    const text = Array.from({ length: 40 }, (_, i) => `Paragraph ${i}. ` + 'More words here. '.repeat(300)).join('\n\n')
    const chunks = prepareSpeech(text)
    expect(chunks.length).toBeGreaterThan(40)
    for (const c of chunks) expect(c.length).toBeLessThanOrEqual(DEFAULT_MAX_CHUNK)
    expect(chunks[0].startsWith('Paragraph 0.')).toBe(true)
    expect(chunks.join(' ').replace(/\s+/g, ' ')).toBe(text.replace(/\n\n/g, ' ').replace(/\s+/g, ' ').trim())
  })
  it('gives nothing for empty or marker-only text', () => {
    expect(prepareSpeech('')).toEqual([])
    expect(prepareSpeech('  \n\n * * * \n')).toEqual([])
  })
})

describe('what to read', () => {
  it('reads the selection when there is one, else everything', () => {
    expect(textToRead('Hello there world', 6, 11)).toBe('there')
    expect(textToRead('Hello there world', 11, 6)).toBe('there')
    expect(textToRead('Hello there world', 4, 4)).toBe('Hello there world')
    expect(textToRead('Hello   world', 5, 8)).toBe('Hello   world')
    expect(textToRead('Hi', 0, 99)).toBe('Hi')
  })
})

describe('speed', () => {
  it('accepts only the four speeds', () => {
    for (const r of SPEECH_RATES) expect(parseRate(r)).toBe(r)
    for (const bad of [2, 0, '1', null, undefined, NaN]) expect(parseRate(bad)).toBe(1)
  })
})

/** A pretend voice: records what it was asked and lets the test play the events. */
function fakeEngine(over: Partial<{ ok: boolean; maxLength: number; speakOk: boolean }> = {}) {
  const speaks: { chunks: string[]; rate: number; cb: SpeechCallbacks }[] = []
  const e: SpeechEngine & { speaks: typeof speaks; stops: number } = {
    speaks,
    stops: 0,
    available: async () => ({ ok: over.ok ?? true, maxLength: over.maxLength ?? 4000 }),
    speak: async (chunks, rate, cb) => {
      speaks.push({ chunks, rate, cb })
      return over.speakOk ?? true
    },
    stop() {
      e.stops++
    }
  }
  return e
}

describe('reading in progress', () => {
  beforeEach(() => {
    stopReading()
    useSpeech.setState({ reading: false, rate: 1 })
  })
  afterEach(() => {
    stopReading()
    onReadingError(null)
    setSpeechEngineForTests(null)
  })

  it('queues the chunks at the chosen speed and ends when the voice is done', async () => {
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    useSpeech.setState({ rate: 1.25 })
    expect(await startReading('# Title\n\nFirst *paragraph*.\n\nSecond.')).toBe('started')
    expect(e.speaks).toHaveLength(1)
    expect(e.speaks[0].chunks).toEqual(['Title', 'First paragraph.', 'Second.'])
    expect(e.speaks[0].rate).toBe(1.25)
    expect(useSpeech.getState().reading).toBe(true)
    e.speaks[0].cb.onDone()
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('says when there is no voice, and when there is nothing to read', async () => {
    setSpeechEngineForTests(fakeEngine({ ok: false }))
    expect(await startReading('Hello')).toBe('no-voice')
    expect(useSpeech.getState().reading).toBe(false)
    setSpeechEngineForTests(fakeEngine({ speakOk: false }))
    expect(await startReading('Hello')).toBe('no-voice')
    expect(useSpeech.getState().reading).toBe(false)
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    expect(await startReading('* * *')).toBe('nothing')
    expect(e.speaks).toHaveLength(0)
  })

  it('splits by the limit the phone reports', async () => {
    const e = fakeEngine({ maxLength: 400 })
    setSpeechEngineForTests(e)
    await startReading('A sentence here. '.repeat(100))
    expect(e.speaks[0].chunks.length).toBeGreaterThan(3)
    for (const c of e.speaks[0].chunks) expect(c.length).toBeLessThan(400)
  })

  it('stops on Stop, and a late end event from the stopped reading changes nothing', async () => {
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    await startReading('One.\n\nTwo.')
    const first = e.speaks[0]
    stopReading()
    expect(useSpeech.getState().reading).toBe(false)
    expect(e.stops).toBeGreaterThan(0)
    await startReading('Three.')
    first.cb.onDone()
    expect(useSpeech.getState().reading).toBe(true)
  })

  it('goes on from the piece being read when the speed changes, and keeps the speed', async () => {
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    await startReading('One.\n\nTwo.\n\nThree.')
    e.speaks[0].cb.onProgress(1)
    await setReadingRate(1.5)
    expect(e.speaks).toHaveLength(2)
    expect(e.speaks[1].chunks).toEqual(['Two.', 'Three.'])
    expect(e.speaks[1].rate).toBe(1.5)
    expect(prefs.readAloudRate).toBe(1.5)
    // Progress and the end of the new reading count; those of the old one do not.
    e.speaks[0].cb.onDone()
    expect(useSpeech.getState().reading).toBe(true)
    e.speaks[1].cb.onProgress(1)
    await setReadingRate(0.8)
    expect(e.speaks[2].chunks).toEqual(['Three.'])
    e.speaks[2].cb.onDone()
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('a speed change while not reading only keeps the speed', async () => {
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    await setReadingRate(0.8)
    expect(e.speaks).toHaveLength(0)
    prefs.readAloudRate = 1.25
    await loadReadingRate()
    expect(useSpeech.getState().rate).toBe(1.25)
    prefs.readAloudRate = 3
    await loadReadingRate()
    expect(useSpeech.getState().rate).toBe(1)
  })

  it('tells the error handler when the voice fails, and ends the reading', async () => {
    const e = fakeEngine()
    setSpeechEngineForTests(e)
    const seen = vi.fn()
    onReadingError(seen)
    await startReading('Hello.')
    e.speaks[0].cb.onError('boom')
    expect(seen).toHaveBeenCalledWith('boom')
    expect(useSpeech.getState().reading).toBe(false)
  })
})

describe('the phone voice and reading generations', () => {
  type Handler = (e: never) => void
  function fakePlugin() {
    const handlers: Record<string, Handler> = {}
    let next = 0
    let release: (() => void) | null = null
    const p = {
      handlers,
      hold: false,
      stops: 0,
      isAvailable: async () => ({ available: true, maxLength: 4000 }),
      speak: async () => {
        const generation = ++next
        if (p.hold) await new Promise<void>((r) => (release = r))
        return { generation }
      },
      release: () => release?.(),
      stop: async () => {
        p.stops++
      },
      addListener: async (name: string, fn: Handler) => {
        handlers[name] = fn
        return { remove: async () => undefined }
      }
    }
    return p
  }
  const emit = (p: ReturnType<typeof fakePlugin>, name: string, e: object) => (p.handlers[name] as unknown as (e: object) => void)(e)

  afterEach(() => {
    stopReading()
    onReadingError(null)
    setSpeechEngineForTests(null)
  })

  it('ignores a late done from an earlier reading', async () => {
    const p = fakePlugin()
    setSpeechEngineForTests(createNativeEngineForTests(p))
    await startReading('One.')
    await startReading('Two.')
    emit(p, 'done', { generation: 1 })
    expect(useSpeech.getState().reading).toBe(true)
    emit(p, 'done', { generation: 2 })
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('holds events that arrive before speak() resolves and drops those of another generation', async () => {
    const p = fakePlugin()
    setSpeechEngineForTests(createNativeEngineForTests(p))
    await startReading('One.')
    p.hold = true
    const starting = startReading('Two.')
    await new Promise((r) => setTimeout(r, 0))
    emit(p, 'done', { generation: 1 })
    p.release()
    await starting
    expect(useSpeech.getState().reading).toBe(true)
  })

  it('I: a reading stopped before the voice was asked to speak never starts the voice', async () => {
    const p = fakePlugin()
    let ready!: () => void
    const listening = new Promise<void>((r) => (ready = r))
    const add = p.addListener
    p.addListener = async (name: string, fn: Handler) => {
      await listening
      return add(name, fn)
    }
    const speak = vi.spyOn(p, 'speak')
    setSpeechEngineForTests(createNativeEngineForTests(p))
    const starting = startReading('One.')
    await new Promise((r) => setTimeout(r, 0))
    // Stop (or the quick note layer opening) while the engine is still getting ready.
    stopReading()
    ready()
    expect(await starting).toBe('started')
    await new Promise((r) => setTimeout(r, 0))
    expect(speak).not.toHaveBeenCalled()
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('ignores an error from an earlier reading but ends the current one on its error', async () => {
    const p = fakePlugin()
    setSpeechEngineForTests(createNativeEngineForTests(p))
    const seen = vi.fn()
    onReadingError(seen)
    await startReading('One.')
    await startReading('Two.')
    emit(p, 'error', { generation: 1, message: 'old' })
    expect(seen).not.toHaveBeenCalled()
    expect(useSpeech.getState().reading).toBe(true)
    emit(p, 'error', { generation: 2, message: 'new' })
    expect(seen).toHaveBeenCalledWith('new')
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('stopReading is safe when nothing is being read', () => {
    expect(() => stopReading()).not.toThrow()
    expect(useSpeech.getState().reading).toBe(false)
  })
})

describe('the browser voice', () => {
  type Utt = { text: string; rate: number; onstart?: () => void; onend?: () => void; onerror?: (e: { error: string }) => void }
  const spoken: Utt[] = []
  let cancels = 0
  beforeEach(() => {
    spoken.length = 0
    cancels = 0
    const g = globalThis as Record<string, unknown>
    g.SpeechSynthesisUtterance = class {
      rate = 1
      constructor(public text: string) {}
    }
    g.window = { speechSynthesis: { speak: (u: Utt) => spoken.push(u), cancel: () => cancels++ } }
    setSpeechEngineForTests(null)
    stopReading()
  })
  afterEach(() => {
    stopReading()
    setSpeechEngineForTests(null)
    const g = globalThis as Record<string, unknown>
    delete g.SpeechSynthesisUtterance
    delete g.window
  })

  it('speaks each chunk, finishes after the last, and cancels on stop', async () => {
    expect(await startReading('One.\n\nTwo.')).toBe('started')
    expect(spoken.map((u) => u.text)).toEqual(['One.', 'Two.'])
    spoken[0].onstart?.()
    spoken[0].onend?.()
    expect(useSpeech.getState().reading).toBe(true)
    spoken[1].onend?.()
    expect(useSpeech.getState().reading).toBe(false)
    await startReading('Again.')
    stopReading()
    expect(cancels).toBeGreaterThan(1)
    spoken[spoken.length - 1].onerror?.({ error: 'canceled' })
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('a voice error on one chunk cancels the rest of the queue and ignores what follows', async () => {
    const seen = vi.fn()
    onReadingError(seen)
    await startReading('One.\n\nTwo.\n\nThree.')
    const before = cancels
    spoken[1].onerror?.({ error: 'synthesis-failed' })
    expect(seen).toHaveBeenCalledWith('synthesis-failed')
    expect(cancels).toBeGreaterThan(before)
    expect(useSpeech.getState().reading).toBe(false)
    seen.mockClear()
    spoken[2].onerror?.({ error: 'synthesis-failed' })
    expect(seen).not.toHaveBeenCalled()
  })

  it('reports no voice when the browser has none', async () => {
    delete (globalThis as Record<string, unknown>).window
    expect(await startReading('Hello')).toBe('no-voice')
  })
})
