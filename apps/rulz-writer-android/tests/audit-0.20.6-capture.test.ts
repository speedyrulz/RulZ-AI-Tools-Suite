import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, expect, it, vi } from 'vitest'

// Quick notes that are not on the computer yet: the text in the box, shared texts, and the question before a computer is
// forgotten. The phone side is played as it is: getPending() empties its list, and nothing comes twice after a restart.
const h = vi.hoisted(() => ({ pending: [] as { text: string; subject: string }[], prefs: {} as Record<string, unknown>, failRead: false, failWrite: false }))
vi.mock('zustand', async () => {
  const { createStore } = await vi.importActual<typeof import('zustand/vanilla')>('zustand/vanilla')
  return {
    create: (init: never) => {
      const api = createStore(init) as unknown as { getState: () => unknown }
      return Object.assign((sel?: (s: unknown) => unknown) => (sel ? sel(api.getState()) : api.getState()), api)
    }
  }
})
vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  registerPlugin: () => ({
    getPending: async () => {
      const items = h.pending
      h.pending = []
      return { pending: items.length > 0, items }
    },
    addListener: async () => ({ remove: async () => undefined })
  })
}))
vi.mock('../src/lib/native', () => ({
  isNative: true,
  onResume: () => undefined,
  deviceName: async () => 'phone',
  loadPref: async (k: string, f: unknown, trouble?: (w: string) => void, check?: (v: unknown) => { value: unknown; sound: boolean }) => {
    if (h.failRead && k === 'captureUnadded') return trouble?.('failed'), f
    if (!(k in h.prefs)) return f
    const found = check ? check(structuredClone(h.prefs[k])) : { value: structuredClone(h.prefs[k]), sound: true }
    if (!found.sound) trouble?.('unreadable')
    return found.value
  },
  savePref: async (k: string, v: unknown) => (h.failWrite ? false : ((h.prefs[k] = structuredClone(v)), true)),
  removePref: async (k: string) => (delete h.prefs[k], true)
}))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('../src/lib/speech', () => ({ stopReading: () => undefined }))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class extends Error {},
  NotSentError: class extends Error {},
  TOO_LARGE: '',
  link: { connected: false, state: { kind: 'idle' }, onState: () => () => undefined, on: () => () => undefined, connect: () => undefined, disconnect: () => undefined, invoke: async () => Promise.reject(new Error('Not connected.')) }
}))
vi.mock('../src/components/ui', () => ({ Badge: 'span', Button: 'button', Spinner: 'i', Sheet: ({ children }: { children: unknown }) => children }))
vi.stubGlobal('window', { matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })
vi.stubGlobal('document', { visibilityState: 'visible', addEventListener: () => undefined, documentElement: { dataset: {}, classList: { toggle: () => undefined } }, querySelector: () => null })

/** The app starts (again): fresh modules over the same stored values. */
async function start() {
  vi.resetModules()
  const store = await import('../src/stores/capture')
  const { useUi } = await import('../src/stores/ui')
  await store.useCapture.getState().init()
  return { ...store, useUi, texts: () => store.useCapture.getState().incoming.map((x) => x.text) }
}
const kept = (): string[] | undefined => (h.prefs.captureUnadded as { text: string }[] | undefined)?.map((x) => x.text)
/** The screen takes the first shared text into its box, as pages/Capture.tsx does. */
const take = (a: Awaited<ReturnType<typeof start>>): void => {
  const first = a.useCapture.getState().incoming[0]
  a.useCapture.getState().setBox(first.text)
  a.useCapture.getState().dropIncoming(first.id)
}

beforeEach(() => Object.assign(h, { pending: [], prefs: {}, failRead: false, failWrite: false }))

it('shared texts not added yet are there again after Android closed the app, in their order', async () => {
  h.pending = [{ text: 'First', subject: '' }, { text: 'Second', subject: '' }]
  const a = await start()
  take(a)
  a.useCapture.getState().setBox('First, edited')
  await a.keepUnaddedNow()
  h.pending = [{ text: 'Third', subject: '' }]
  const b = await start()
  expect(b.texts()).toEqual(['First, edited', 'Second', 'Third'])
  expect(b.useUi.getState().captureOpen).toBe(true)
})
it('typing is written by itself within about a second', async () => {
  const a = await start()
  vi.useFakeTimers()
  try {
    for (const t of ['I', 'Id', 'Idea']) a.useCapture.getState().setBox(t)
    await vi.advanceTimersByTimeAsync(1100)
  } finally {
    vi.useRealTimers()
  }
  expect(kept()).toEqual(['Idea'])
})
it('a text that was added, or given up with the screen, does not come back', async () => {
  const a = await start()
  a.openCapture()
  a.useCapture.getState().setBox('Typed')
  await a.keepUnaddedNow()
  expect(kept()).toEqual(['Typed'])
  a.useUi.getState().closeCapture()
  await a.keepUnaddedNow()
  const b = await start()
  expect(b.texts()).toEqual([])
  expect(b.useUi.getState().captureOpen).toBe(false)
})
it('stored texts that could not be read are not written over', async () => {
  h.prefs.captureUnadded = [{ text: 'Kept before' }]
  h.failRead = true
  const a = await start()
  a.useCapture.getState().setBox('New')
  await a.keepUnaddedNow()
  expect(kept()).toEqual(['Kept before'])
  h.failRead = false
  await a.keepUnaddedNow()
  expect(a.texts()).toEqual(['Kept before'])
  expect(kept()).toEqual(['New', 'Kept before'])
})
it('damaged stored texts are told, and what can be read is used', async () => {
  h.prefs.captureUnadded = [{ text: 'Good' }, 7]
  const a = await start()
  expect(a.texts()).toEqual(['Good'])
  const { toast } = await import('sonner')
  expect(toast.error).toHaveBeenCalled()
})
it('a write that failed is tried again', async () => {
  const a = await start()
  h.failWrite = true
  a.useCapture.getState().setBox('Text')
  await a.keepUnaddedNow()
  h.failWrite = false
  await a.keepUnaddedNow()
  expect(kept()).toEqual(['Text'])
})
it('forgetting a computer warns about quick notes still waiting for it', async () => {
  const a = await start()
  const { useLink } = await import('../src/stores/link')
  const { ForgetComputerSheet } = await import('../src/components/WaitingTexts')
  await useLink.getState().load()
  await useLink.getState().add({ name: 'pc', host: '100.1.2.3', port: 7421, token: 't' })
  const computer = useLink.getState().computers[0]
  const sheet = (): string => renderToStaticMarkup(createElement(ForgetComputerSheet, { computer, onClose: () => undefined }))
  expect(sheet()).not.toContain('not been sent yet')
  expect((await a.useCapture.getState().submit({ folder: 'C:\\F', projectTitle: 'F', entryId: null, entryName: 'Inbox', text: 'Do not lose me' })).status).toBe('queued')
  expect(sheet()).toContain('1 text written for this computer has not been sent yet')
})
it('a note kept just before the app was closed is not offered again as text', async () => {
  const a = await start()
  a.useCapture.getState().setBox('Only once')
  await a.keepUnaddedNow()
  const { useLink } = await import('../src/stores/link')
  await useLink.getState().load()
  await useLink.getState().add({ name: 'pc', host: '100.1.2.3', port: 7421, token: 't' })
  await a.useCapture.getState().submit({ folder: 'F', projectTitle: 'F', entryId: null, entryName: 'Inbox', text: 'Only once' })
  // The note is written, the box is not emptied yet: Android closes the app here.
  expect(kept()).toEqual(['Only once'])
  const b = await start()
  expect(b.texts()).toEqual([])
  expect(Object.values(b.useCapture.getState().queue).flat().map((n) => n.text)).toEqual(['Only once'])
  await b.keepUnaddedNow()
  expect(kept()).toEqual([])
})
it('another text that reads the same as a waiting note is not taken for it', async () => {
  h.pending = [{ text: 'Same', subject: '' }, { text: 'Same', subject: '' }]
  const a = await start()
  const { useLink } = await import('../src/stores/link')
  await useLink.getState().load()
  await useLink.getState().add({ name: 'pc', host: '100.1.2.3', port: 7421, token: 't' })
  take(a)
  const onKept = (): void => a.useCapture.getState().setBox('')
  await a.useCapture.getState().submit({ folder: 'F', projectTitle: 'F', entryId: null, entryName: 'Inbox', text: 'Same', onKept })
  take(a)
  await a.keepUnaddedNow()
  expect(kept()).toEqual(['Same'])
  expect((await start()).texts()).toEqual(['Same'])
})
