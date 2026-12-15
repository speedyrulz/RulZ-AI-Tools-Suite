import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'

// Quick notes on screen: the capture page is a layer over the current view (Back is never trapped), opening it stops
// reading aloud, shared texts are never merged or dropped, and without a computer the text can only be copied.

const h = vi.hoisted(() => ({
  stops: 0,
  shares: [] as { text: string; subject?: string }[],
  /** Shares the phone kept before the app asked, handed over in one answer (CapturePlugin's FIFO). */
  batch: null as null | { text: string; subject: string }[],
  shareListener: null as null | (() => void),
  prefs: {} as Record<string, unknown>
}))

vi.mock('@capacitor/core', () => ({
  Capacitor: { isNativePlatform: () => true },
  registerPlugin: () => ({
    getPending: async () => {
      if (h.batch) {
        const items = h.batch
        h.batch = null
        return { pending: items.length > 0, items }
      }
      const next = h.shares.shift()
      return next ? { pending: true, ...next } : { pending: false }
    },
    addListener: async (_event: string, fn: () => void) => {
      h.shareListener = fn
      return { remove: async () => undefined }
    }
  })
}))
vi.mock('../src/lib/native', () => ({
  isNative: true,
  loadPref: async (key: string, fallback: unknown) => (key in h.prefs ? structuredClone(h.prefs[key]) : fallback),
  savePref: async (key: string, value: unknown) => {
    h.prefs[key] = structuredClone(value)
    return true
  }
}))
vi.mock('../src/lib/speech', () => ({ stopReading: () => void h.stops++ }))
vi.mock('../src/lib/remote', () => ({
  RemoteError: class extends Error {},
  link: {
    connected: false,
    state: { kind: 'idle' },
    onState: () => () => undefined,
    on: () => () => undefined,
    invoke: async () => {
      throw new Error('Not connected.')
    }
  }
}))

const tick = (): Promise<void> => new Promise((r) => setImmediate(r))

beforeEach(() => {
  vi.resetModules()
  h.stops = 0
  h.shares = []
  h.batch = null
  h.shareListener = null
  h.prefs = {}
})

describe('8. the capture layer', () => {
  it('does not trap Back: a quick note opened over Settings goes back to Settings, then to the projects', async () => {
    const { useUi } = await import('../src/stores/ui')
    const ui = useUi.getState() as ReturnType<typeof useUi.getState> & { openCapture?: () => void; closeCapture?: () => void }
    const open = (): void => (ui.openCapture ? ui.openCapture() : ui.go('capture' as never))
    const close = (): void => (ui.closeCapture ? ui.closeCapture() : useUi.getState().back())
    ui.go('settings')
    open()
    close()
    expect(useUi.getState().view).toBe('settings')
    useUi.getState().back()
    expect(useUi.getState().view).toBe('projects')
  })

  it('stops reading aloud when shared text opens it', async () => {
    h.shares.push({ text: 'Ferry times' })
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await tick()
    expect(h.stops).toBeGreaterThan(0)
  })

  it('without a computer shows the shared text with “Add a computer first” and Copy, and nothing to add it with', async () => {
    const { useLink } = await import('../src/stores/link')
    // A server render reads each store's initial state.
    Object.assign(useLink.getInitialState(), { loaded: true, computers: [], currentId: null })
    const { useCapture } = await import('../src/stores/capture')
    const s = useCapture.getState() as unknown as { incoming: unknown }
    useCapture.setState({ incoming: (Array.isArray(s.incoming) ? [{ id: 1, text: 'Ferry times' }] : { id: 1, text: 'Ferry times' }) as never })
    const mod = (await import('../src/pages/Capture')) as unknown as Record<string, ComponentType>
    const Body = mod.CaptureBody ?? mod.Capture
    const html = renderToStaticMarkup(createElement(Body))
    expect(html).toContain('Add a computer first')
    expect(html).toContain('Ferry times')
    expect(html).toContain('Copy')
    expect(html).not.toContain('Add note')
  })
})

describe('9. shared text', () => {
  it('keeps two texts shared one after the other before the screen took the first', async () => {
    h.shares.push({ text: 'First share' })
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    h.shares.push({ text: 'Second share' })
    h.shareListener?.()
    await tick()
    const incoming = useCapture.getState().incoming as unknown
    const list = (Array.isArray(incoming) ? incoming : incoming ? [incoming] : []) as { text: string }[]
    expect(list.map((x) => x.text)).toEqual(['First share', 'Second share'])
  })

  it('G: takes shares the phone kept before the app asked as separate notes, in order (an empty one is skipped)', async () => {
    h.batch = [
      { text: 'First share', subject: '' },
      { text: '', subject: '' },
      { text: 'Second share', subject: 'Ferry' }
    ]
    const { useCapture } = await import('../src/stores/capture')
    await useCapture.getState().init()
    await tick()
    expect(useCapture.getState().incoming.map((x) => x.text)).toEqual(['First share', 'Ferry\nSecond share'])
  })
})

describe('A, B and K: the quick note screen’s decisions (pure helpers)', () => {
  it('A: after an add, the box is cleared only when it still holds the text that was added', async () => {
    const { draftAfterAdd } = await import('../src/lib/capture')
    expect(draftAfterAdd('Hello', 'Hello')).toBe('')
    expect(draftAfterAdd('Hello', 'Hello, and then')).toBe('Hello, and then')
    expect(draftAfterAdd('Hello', 'Other')).toBe('Other')
    expect(draftAfterAdd('Hello', '')).toBe('')
  })

  it('K: Back while “Discard this note?” is showing closes the question', async () => {
    const { captureBack } = await import('../src/lib/capture')
    expect(captureBack({ asking: true, phase: 'idle', text: 'Hello', submitted: '' })).toBe('keep-writing')
    expect(captureBack({ asking: true, phase: 'kept', text: 'More', submitted: 'Hello' })).toBe('keep-writing')
  })

  it('B: Back waits only until the note is kept on the phone, then closes (or asks about new text)', async () => {
    const { captureBack } = await import('../src/lib/capture')
    expect(captureBack({ asking: false, phase: 'saving', text: 'Hello', submitted: 'Hello' })).toBe('wait')
    // Kept on the phone and still being delivered: the text in the box is safe.
    expect(captureBack({ asking: false, phase: 'kept', text: 'Hello', submitted: 'Hello' })).toBe('close')
    // Typed while it was being added: that new text would be lost.
    expect(captureBack({ asking: false, phase: 'kept', text: 'Hello again', submitted: 'Hello' })).toBe('ask')
    expect(captureBack({ asking: false, phase: 'idle', text: 'Hello', submitted: '' })).toBe('ask')
    expect(captureBack({ asking: false, phase: 'idle', text: ' \n', submitted: '' })).toBe('close')
  })
})

describe('11. final round: unknown outcomes on screen, Back with more shares waiting (pure helpers)', () => {
  const UNKNOWN = 'could not be confirmed; Try again checks whether it was added'

  it('3: says an unknown outcome could not be confirmed, never that it was not added, and offers no other entry', async () => {
    const { submitMessage, closedToast, deleteQuestion, unconfirmedLine } = await import('../src/lib/capture')
    const refused = { status: 'refused' as const, error: 'The disk is full.', unconfirmed: true }
    const lost = { status: 'queued' as const, unconfirmed: true }
    for (const text of [submitMessage(refused, 'Inbox', 'Desk')!.message, submitMessage(lost, 'Inbox', 'Desk')!.message, closedToast(refused, 'Inbox', 'Desk')!.text]) {
      expect(text).toContain(UNKNOWN)
      expect(text).not.toMatch(/did not add|never added|not added anywhere|another entry/)
    }
    expect(closedToast(refused, 'Inbox', 'Desk')!.kind).toBe('error')
    const unknownNote = { sentCount: 1 }
    expect(deleteQuestion(unknownNote)).toContain(UNKNOWN)
    expect(deleteQuestion(unknownNote)).not.toMatch(/not added anywhere|never added/)
    expect(unconfirmedLine(unknownNote)).toContain(UNKNOWN)
    // While it is being sent, every note has a count stored: nothing is said then.
    expect(unconfirmedLine(unknownNote, true)).toBeNull()
    // A lost answer after the screen closed is said too.
    const toast = closedToast(lost, 'Inbox', 'Desk')!
    expect(toast.text).toContain(UNKNOWN)
    expect(toast.text).not.toMatch(/did not add|another entry/)
  })

  it('3: a plain refusal still says it was not added and offers another entry', async () => {
    const { submitMessage, closedToast, deleteQuestion, unconfirmedLine } = await import('../src/lib/capture')
    const refused = { status: 'refused' as const, error: 'No.' }
    expect(submitMessage(refused, 'Inbox', 'Desk')).toMatchObject({ kind: 'refused' })
    expect(submitMessage(refused, 'Inbox', 'Desk')!.message).toMatch(/did not add it.*another entry/)
    expect(closedToast(refused, 'Inbox', 'Desk')!.text).toMatch(/did not add the note/)
    expect(closedToast({ status: 'added' }, 'Inbox', 'Desk')).toEqual({ kind: 'success', text: 'Added to Inbox.' })
    expect(closedToast({ status: 'queued' }, 'Inbox', 'Desk')).toBeNull()
    expect(submitMessage({ status: 'added' }, 'Inbox', 'Desk')).toBeNull()
    expect(deleteQuestion({})).toBe('Delete this note? It is not added anywhere.')
    expect(unconfirmedLine({})).toBeNull()
  })

  it('4: Back after the note is kept (or with an empty box) shows the next shared text when one waits, instead of closing', async () => {
    const { captureBack } = await import('../src/lib/capture')
    expect(captureBack({ asking: false, phase: 'kept', text: 'Hello', submitted: 'Hello', waiting: 1 })).toBe('next')
    expect(captureBack({ asking: false, phase: 'idle', text: '', submitted: '', waiting: 2 })).toBe('next')
    // Nothing waiting: it closes as before; text that would be lost is still asked about first.
    expect(captureBack({ asking: false, phase: 'kept', text: 'Hello', submitted: 'Hello', waiting: 0 })).toBe('close')
    expect(captureBack({ asking: false, phase: 'idle', text: 'Draft', submitted: '', waiting: 1 })).toBe('ask')
    expect(captureBack({ asking: false, phase: 'saving', text: 'Hello', submitted: 'Hello', waiting: 1 })).toBe('wait')
    expect(captureBack({ asking: true, phase: 'idle', text: 'Draft', submitted: '', waiting: 1 })).toBe('keep-writing')
  })

  it('3 (review): a shared text identical to the note being added is not cleared, nor dropped by Back, when it came into the box since', async () => {
    const { draftAfterAdd, captureBack } = await import('../src/lib/capture')
    // The box holds another draft (the second share) with the same text as the note that was added.
    expect(draftAfterAdd('Share', 'Share', false)).toBe('Share')
    expect(draftAfterAdd('Share', 'Share', true)).toBe('')
    expect(draftAfterAdd('Share', 'Share')).toBe('')
    expect(captureBack({ asking: false, phase: 'kept', text: 'Share', submitted: 'Share', sameDraft: false, waiting: 0 })).toBe('ask')
    expect(captureBack({ asking: false, phase: 'kept', text: 'Share', submitted: 'Share', sameDraft: true, waiting: 0 })).toBe('close')
  })

  it('4: the emptied box takes the next shared text once the note being added is kept, without waiting for its delivery', async () => {
    const { takesNextShare } = await import('../src/lib/capture')
    expect(takesNextShare({ phase: 'kept', asking: false, text: '', waiting: 1 })).toBe(true)
    expect(takesNextShare({ phase: 'idle', asking: false, text: '', waiting: 1 })).toBe(true)
    expect(takesNextShare({ phase: 'saving', asking: false, text: '', waiting: 1 })).toBe(false)
    expect(takesNextShare({ phase: 'kept', asking: false, text: 'Hello', waiting: 1 })).toBe(false)
    expect(takesNextShare({ phase: 'idle', asking: true, text: '', waiting: 1 })).toBe(false)
    expect(takesNextShare({ phase: 'idle', asking: false, text: '', waiting: 0 })).toBe(false)
  })
})

describe('9. the form’s choices and the waiting notes (pure helpers)', () => {
  const note = (id: string, extra: Record<string, unknown> = {}) => ({
    id,
    computerId: 'pc1',
    folder: 'F',
    projectTitle: 'Ferry',
    entryId: null as string | null,
    entryName: 'Inbox',
    text: `Note ${id}`,
    createdAt: 0,
    block: `B${id}`,
    ...extra
  })

  it('keeps the chosen entry through a reload, follows the Inbox while untouched, and asks again when the entry is gone', async () => {
    const { nextEntryChoice } = await import('../src/lib/capture')
    const list = [
      { id: 'inbox', name: 'Inbox', kind: 'other' },
      { id: 'mara', name: 'Mara', kind: 'character' }
    ]
    expect(nextEntryChoice({ entryId: '', touched: false, name: '' }, list)).toEqual({ entryId: 'inbox', gone: null })
    expect(nextEntryChoice({ entryId: 'mara', touched: true, name: 'Mara' }, list)).toEqual({ entryId: 'mara', gone: null })
    expect(nextEntryChoice({ entryId: 'mara', touched: true, name: 'Mara' }, list.slice(0, 1))).toEqual({ entryId: '', gone: 'Mara' })
    expect(nextEntryChoice({ entryId: '', touched: true, name: '' }, list)).toEqual({ entryId: 'inbox', gone: null })
    expect(nextEntryChoice({ entryId: 'mara', touched: false, name: 'Mara' }, [])).toEqual({ entryId: '', gone: null })
  })

  it('keeps the chosen project while the list reloads or is empty, and chooses again for another computer', async () => {
    const { nextProjectChoice } = await import('../src/lib/capture')
    const projects = [
      { folder: 'A', title: 'A' },
      { folder: 'B', title: 'B' }
    ]
    expect(nextProjectChoice('B', projects, 'A', false)).toBe('B')
    expect(nextProjectChoice('B', [], 'A', false)).toBe('B')
    expect(nextProjectChoice('C', projects, 'A', false)).toBe('A')
    expect(nextProjectChoice('B', projects, 'A', true)).toBe('A')
    expect(nextProjectChoice('', projects, 'A', false)).toBe('A')
  })

  it('says which refused note a waiting one waits for, the Inbox chosen either way being one destination', async () => {
    const { sendable, waitingFor } = await import('../src/lib/capture')
    const list = [note('1', { error: 'No.' }), note('2', { entryId: 'inbox', inbox: true }), note('3', { entryId: 'inbox' }), note('4', { entryId: 'mara', entryName: 'Mara' })]
    expect(sendable(list as never).map((n) => n.id)).toEqual(['4'])
    expect(waitingFor(list as never, '2')?.id).toBe('1')
    // Behind note 2 (same entry id), so behind note 1 too.
    expect(waitingFor(list as never, '3')?.id).toBe('1')
    expect(waitingFor(list as never, '1')).toBeNull()
    expect(waitingFor(list as never, '4')).toBeNull()
    // A held note (not kept yet, or waiting for the open entry) holds back the ones behind it the same way.
    expect(sendable([note('5'), note('6')] as never, (n) => n.id === '5').map((n) => n.id)).toEqual([])
  })

  it('reads a queue saved by 0.17.0 (no block yet) and keeps the new fields only when they make sense', async () => {
    const { sanitizeQueue, noteBlock } = await import('../src/lib/capture')
    const old = { id: 'a', computerId: 'pc1', folder: 'F', projectTitle: 'Ferry', entryId: null, entryName: 'Inbox', text: 'Hi', createdAt: 5 }
    const q = sanitizeQueue({
      pc1: [old, { ...note('b'), sentCount: 2, resolvedEntryId: 'inbox', inbox: true, error: 'No.' }, { ...note('c'), sentCount: -1, resolvedEntryId: 'inbox', inbox: 'yes' }]
    })
    expect(q.pc1[0].block).toBe(noteBlock('Hi', 5))
    expect(q.pc1[1]).toMatchObject({ block: 'Bb', sentCount: 2, resolvedEntryId: 'inbox', inbox: true, error: 'No.' })
    expect(q.pc1[2].sentCount).toBeUndefined()
    // The entry of a save goes with its count.
    expect(q.pc1[2].resolvedEntryId).toBeUndefined()
    expect(q.pc1[2].inbox).toBeUndefined()
  })

  it('makes the note text the way the computer keeps it', async () => {
    const { cleanNote } = await import('../src/lib/capture')
    expect(cleanNote('Smile \uD83D\r\nnow  \r\n')).toBe('Smile �\nnow')
    expect(cleanNote('Fine 😀')).toBe('Fine 😀')
    expect(cleanNote('\uDE00 alone')).toBe('� alone')
  })

  it('closes the layer from the back button when no layer asked to handle it', async () => {
    const { useUi } = await import('../src/stores/ui')
    const { requestCaptureBack } = await import('../src/pages/Capture')
    useUi.getState().openCapture()
    requestCaptureBack()
    expect(useUi.getState().captureOpen).toBe(false)
  })
})
