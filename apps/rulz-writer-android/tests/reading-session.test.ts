import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const h = vi.hoisted(() => ({ saved: [] as string[], app: [] as ((s: { isActive: boolean }) => void)[] }))
vi.mock('../src/lib/native', () => ({
  isNative: true,
  loadPref: async (_key: string, fallback: unknown) => fallback,
  savePref: async (key: string) => (h.saved.push(key), true)
}))
vi.mock('@capacitor/app', () => ({
  App: {
    addListener: async (_name: string, fn: (s: { isActive: boolean }) => void) => {
      h.app.push(fn)
      return { remove: async () => void h.app.splice(h.app.indexOf(fn), 1) }
    }
  }
}))

import {
  appendSections,
  createNativeEngineForTests,
  listenForLeaving,
  nextParagraph,
  nextSection,
  onReadingError,
  pauseReading,
  previousParagraph,
  previousSection,
  resumeReading,
  setReadingRate,
  setSpeechEngineForTests,
  startSession,
  stopReading,
  useSpeech,
  type ReadingSection
} from '../src/lib/speech'

/** A pretend Tts plugin: every speak gets a generation; the test plays its events. */
function fakePlugin() {
  const handlers: Record<string, unknown> = {}
  const p = {
    speaks: [] as { chunks: string[]; rate: number; generation: number }[],
    calls: [] as string[],
    maxLength: 4000,
    isAvailable: async () => ({ available: true, maxLength: p.maxLength }),
    speak: async (o: { chunks: string[]; rate: number }) => {
      const generation = p.speaks.length + 1
      p.speaks.push({ ...o, generation })
      p.calls.push('speak')
      return { generation }
    },
    stop: async () => void p.calls.push('stop'),
    addListener: async (name: string, fn: (e: never) => void) => {
      handlers[name] = fn
      return { remove: async () => undefined }
    },
    last: () => p.speaks[p.speaks.length - 1],
    emit: (name: string, e: object = {}, generation = p.last().generation) => (handlers[name] as (e: object) => void)({ generation, ...e })
  }
  return p
}

const section = (id: string, text: ReadingSection['text'], title?: string): ReadingSection => ({ id, label: `Label ${id}`, text, title, kind: 'chapter' })
const settle = () => new Promise((r) => setTimeout(r, 0))
const state = () => useSpeech.getState()

let p: ReturnType<typeof fakePlugin>
beforeEach(() => {
  stopReading()
  h.saved.length = 0
  useSpeech.setState({ rate: 1 })
  p = fakePlugin()
  setSpeechEngineForTests(createNativeEngineForTests(p))
})
afterEach(() => {
  stopReading()
  onReadingError(null)
  setSpeechEngineForTests(null)
})

describe('a session of sections', () => {
  it('says the title and then the text, goes on to the next section, and ends', async () => {
    const load = vi.fn(async () => '**Second** text.')
    expect(await startSession([section('a', 'One.\n\nTwo.', 'The quay'), section('b', load)])).toBe('started')
    expect(p.last().chunks).toEqual(['The quay', 'One.', 'Two.'])
    expect(state()).toMatchObject({ reading: true, status: 'playing', sectionCount: 2, section: { id: 'a', label: 'Label a', index: 0 } })
    p.emit('done')
    await settle()
    expect(p.last().chunks).toEqual(['Second text.'])
    expect(state().section?.id).toBe('b')
    p.emit('done')
    await settle()
    expect(state()).toMatchObject({ reading: false, status: 'idle', section: null })
    expect(load).toHaveBeenCalledTimes(1)
  })

  it('skips sections that cannot be loaded and remembers their names', async () => {
    const bad = async () => Promise.reject(new Error('gone'))
    await startSession([section('a', bad), section('b', 'Text.'), section('c', bad), section('d', 'More.')])
    expect(p.last().chunks).toEqual(['Text.'])
    p.emit('done')
    await settle()
    expect(p.last().chunks).toEqual(['More.'])
    expect(state().skipped).toEqual(['Label a', 'Label c'])
    stopReading()
    expect(state().skipped).toEqual(['Label a', 'Label c'])
  })

  it('has nothing to read when every section fails', async () => {
    expect(await startSession([section('a', async () => Promise.reject(new Error()))])).toBe('nothing')
    expect(state()).toMatchObject({ reading: false, skipped: ['Label a'] })
    expect(p.speaks).toHaveLength(0)
  })

  it('pauses and resumes at the start of the current paragraph, also a split one', async () => {
    p.maxLength = 200
    const long = 'This is a sentence of the long paragraph. '.repeat(8).trim()
    await startSession([section('a', `Short.\n\n${long}\n\nLast.`)])
    const all = p.last().chunks
    expect(all.length).toBeGreaterThan(4)
    p.emit('progress', { index: 3 }) // the third piece of the long paragraph
    pauseReading()
    expect(state()).toMatchObject({ reading: true, status: 'paused' })
    expect(p.calls.at(-1)).toBe('stop')
    await resumeReading()
    expect(p.last().chunks).toEqual(all.slice(1))
  })

  it('skips by paragraph, not by piece, and across sections', async () => {
    p.maxLength = 200
    const long = 'This is a sentence of the long paragraph. '.repeat(8).trim()
    await startSession([section('a', `${long}\n\nEnd of a.`), section('b', async () => 'First of b.\n\nEnd of b.')])
    await nextParagraph()
    expect(p.last().chunks).toEqual(['End of a.'])
    await nextParagraph()
    expect(p.last().chunks).toEqual(['First of b.', 'End of b.'])
    await previousParagraph()
    expect(p.last().chunks).toEqual(['End of a.'])
    await previousParagraph()
    expect(p.last().chunks[0].startsWith('This is')).toBe(true)
    await previousParagraph()
    expect(p.last().chunks[0].startsWith('This is')).toBe(true)
    await nextSection()
    expect(state().section?.id).toBe('b')
    await previousSection()
    expect(state().section?.id).toBe('a')
    await nextSection()
    await nextSection() // already the last one
    expect(state().section?.id).toBe('b')
  })

  it('goes back over a section with nothing in it to the last paragraph before it', async () => {
    await startSession([section('a', 'One.\n\nTwo.'), section('b', ''), section('c', 'Three.')], { startAt: 'c' })
    await previousParagraph()
    expect(p.last().chunks).toEqual(['Two.'])
  })

  it('skips while paused and stays paused', async () => {
    await startSession([section('a', 'One.\n\nTwo.'), section('b', async () => 'Three.')])
    pauseReading()
    const n = p.speaks.length
    await nextSection()
    expect(state()).toMatchObject({ status: 'paused', section: { id: 'b' } })
    await nextParagraph() // nothing after: stays
    expect(state()).toMatchObject({ reading: true, status: 'paused', section: { id: 'b' } })
    await previousParagraph()
    expect(state().section?.id).toBe('a')
    expect(p.speaks).toHaveLength(n)
    await resumeReading()
    expect(p.last().chunks).toEqual(['Two.'])
  })

  it('ends when skipping past the end while playing', async () => {
    await startSession([section('a', 'One.')])
    await nextParagraph()
    expect(state().reading).toBe(false)
  })

  it('ignores late events after pause, skip and stop', async () => {
    await startSession([section('a', 'One.\n\nTwo.\n\nThree.'), section('b', 'Four.')])
    pauseReading()
    p.emit('done', {}, 1)
    await settle()
    expect(state()).toMatchObject({ status: 'paused', section: { id: 'a' } })
    await resumeReading()
    await nextParagraph()
    p.emit('progress', { index: 2 }, 2)
    p.emit('done', {}, 2)
    await settle()
    expect(state().section?.id).toBe('a')
    pauseReading()
    await resumeReading()
    expect(p.last().chunks).toEqual(['Two.', 'Three.'])
    const old = p.last().generation
    stopReading()
    p.emit('done', {}, old)
    await settle()
    expect(state().reading).toBe(false)
  })

  it('a load that ends after a skip or a stop changes nothing', async () => {
    let release!: (t: string) => void
    await startSession([section('a', 'One.'), section('b', () => new Promise<string>((r) => (release = r))), section('c', 'Three.')])
    p.emit('done')
    await settle()
    expect(state().status).toBe('loading')
    await nextSection()
    release('Two.')
    await settle()
    expect(p.last().chunks).toEqual(['Three.'])
    expect(state().section?.id).toBe('c')
  })

  it('stays paused when paused while the next section loads', async () => {
    let release!: (t: string) => void
    await startSession([section('a', 'One.'), section('b', () => new Promise<string>((r) => (release = r)))])
    p.emit('done')
    await settle()
    pauseReading()
    release('Two.')
    await settle()
    expect(p.speaks).toHaveLength(1)
    expect(state().status).toBe('paused')
    await resumeReading()
    expect(p.last().chunks).toEqual(['Two.'])
  })

  it('changes speed while reading, and while paused without starting', async () => {
    await startSession([section('a', 'One.\n\nTwo.')])
    p.emit('progress', { index: 1 })
    await setReadingRate(1.5)
    expect(p.last()).toMatchObject({ chunks: ['Two.'], rate: 1.5 })
    pauseReading()
    const n = p.speaks.length
    await setReadingRate(0.8)
    expect(p.speaks).toHaveLength(n)
    expect(state().status).toBe('paused')
    await resumeReading()
    expect(p.last()).toMatchObject({ chunks: ['Two.'], rate: 0.8 })
  })

  it('takes sections appended while reading, once, and refuses after the end', async () => {
    await startSession([section('a', 'One.')], { key: 'adventure:1' })
    expect(appendSections('other', [section('x', 'No.')])).toBe(false)
    expect(appendSections('adventure:1', [section('b', 'Two.')])).toBe(true)
    expect(appendSections('adventure:1', [section('b', 'Two.'), section('a', 'One.')])).toBe(true)
    expect(state().sectionIds).toEqual(['a', 'b'])
    p.emit('done')
    await settle()
    expect(p.last().chunks).toEqual(['Two.'])
    p.emit('done')
    await settle()
    expect(appendSections('adventure:1', [section('c', 'Three.')])).toBe(false)
    expect(p.speaks).toHaveLength(2)
    expect(state().reading).toBe(false)
  })

  it('starts at the section asked for', async () => {
    await startSession([section('a', 'One.'), section('b', 'Two.')], { startAt: 'b' })
    expect(p.last().chunks).toEqual(['Two.'])
  })

  it('pauses when the voice is interrupted (audio focus), and keeps the place', async () => {
    await startSession([section('a', 'One.\n\nTwo.')])
    p.emit('progress', { index: 1 })
    p.emit('interrupted')
    expect(state().status).toBe('paused')
    await resumeReading()
    expect(p.last().chunks).toEqual(['Two.'])
  })

  it('tells the error handler when the voice cannot go on in a later section', async () => {
    const seen = vi.fn()
    onReadingError(seen)
    await startSession([section('a', 'One.'), section('b', 'Two.')])
    p.speak = async () => Promise.reject(new Error('no'))
    p.emit('done')
    await settle()
    expect(seen).toHaveBeenCalled()
    expect(state().reading).toBe(false)
  })

  it('saves and sends nothing but the speed', async () => {
    await startSession([section('a', 'One.\n\nTwo.')])
    pauseReading()
    await resumeReading()
    await nextParagraph()
    stopReading()
    expect(h.saved).toEqual([])
    await setReadingRate(1.25)
    expect(h.saved).toEqual(['readAloudRate'])
  })
})

describe('leaving the app', () => {
  let visibility = 'visible'
  let onChange: (() => void) | null = null
  let off: () => void
  beforeEach(async () => {
    visibility = 'visible'
    vi.stubGlobal('document', {
      get visibilityState() {
        return visibility
      },
      addEventListener: (_: string, fn: () => void) => (onChange = fn),
      removeEventListener: () => (onChange = null)
    })
    off = listenForLeaving()
    await settle()
  })
  afterEach(() => {
    off()
    vi.unstubAllGlobals()
  })

  it('pauses, silences the voice (which lets the screen sleep), and never starts again by itself', async () => {
    await startSession([section('a', 'One.')])
    h.app[0]({ isActive: false })
    visibility = 'hidden'
    onChange!()
    expect(state().status).toBe('paused')
    expect(p.calls.at(-1)).toBe('stop')
    visibility = 'visible'
    onChange!()
    h.app[0]({ isActive: true })
    await settle()
    expect(state().status).toBe('paused')
    expect(p.speaks).toHaveLength(1)
  })

  it('a reading started while the app is away starts paused', async () => {
    h.app[0]({ isActive: false })
    expect(await startSession([section('a', 'One.')])).toBe('started')
    expect(state().status).toBe('paused')
    expect(p.speaks).toHaveLength(0)
    h.app[0]({ isActive: true })
  })
})
