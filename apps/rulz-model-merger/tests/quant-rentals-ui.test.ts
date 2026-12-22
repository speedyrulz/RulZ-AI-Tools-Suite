// The Quantize page with vast.ai rentals on: the card of rented machines, its store, the badge on the side bar, the
// confirmations, and the rental controls that were off in 0.28/0.29. Needs DOM types like quant-store.test.ts, so this file
// is typechecked by tsconfig.web.json (it reads no files: the tests that read source are in quant-wiring.test.ts).
import { createElement, isValidElement, type ReactElement, type ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { QuantKeysStatus, QuantMeasureJob, QuantOpenRental, QuantRentals, QuantRentalStranger } from '../src/shared/quant'

vi.setConfig({ testTimeout: 30000 })

// ---- fixtures ----

const open = (over: Partial<QuantOpenRental> = {}): QuantOpenRental => ({
  id: 'job1',
  label: 'mqo-rmm-job1-0a1b2c3d',
  name: 'flux_dev',
  startedAt: Date.UTC(2026, 11, 21, 9, 30),
  state: 'running',
  text: 'Rented for the measurement that is going now. The machine is destroyed when the run ends.',
  machines: [],
  gpuName: 'RTX 5090',
  dph: 0.4,
  capUsd: 3,
  maxHours: 2,
  checkedAt: null,
  canDestroy: false,
  canDismiss: false,
  ...over
})
const stranger = (over: Partial<QuantRentalStranger> = {}): QuantRentalStranger => ({ id: 777, label: 'mqo-rmm-other-ffeeddcc', status: 'running', dph: 0.55, ...over })
const rentals = (over: Partial<QuantRentals> = {}): QuantRentals => ({ open: [], strangers: [], problems: [], checking: false, checkedAt: null, ...over })
const alive = (over: Partial<QuantOpenRental> = {}): QuantOpenRental =>
  open({
    state: 'alive',
    text: 'vast.ai still lists instance 123 (mqo-rmm-job1-0a1b2c3d). It costs money until it is destroyed. Destroy it here or in the vast.ai console now: https://cloud.vast.ai/instances/',
    machines: [{ id: 123, status: 'running', dph: 0.4 }],
    canDestroy: true,
    ...over
  })
const unknown = (over: Partial<QuantOpenRental> = {}): QuantOpenRental =>
  open({ state: 'unknown', text: 'vast.ai did not say what became of the rented machine (mqo-rmm-job1-0a1b2c3d). Check the vast.ai console now: https://cloud.vast.ai/instances/', canDismiss: true, ...over })

// ---- a mocked window.rulz, as in quant-store.test.ts ----

type Handler = (payload: unknown) => void
const handlers = new Map<string, Handler>()
const invoke = vi.fn()

async function fresh() {
  vi.resetModules()
  handlers.clear()
  invoke.mockReset()
  ;(globalThis as unknown as { window: unknown }).window = {
    rulz: {
      invoke,
      on: (ch: string, h: Handler) => {
        handlers.set(ch, h)
        return () => handlers.delete(ch)
      }
    },
    setTimeout,
    clearTimeout
  }
  const store = await import('../src/renderer/src/stores/quantRentals')
  const card = await import('../src/renderer/src/components/quant/RentalsCard')
  const lib = await import('../src/renderer/src/lib/quantVast')
  return { ...store, ...card, ...lib }
}

const flush = () => new Promise((r) => setTimeout(r, 0))

/** All text and all buttons (text, onClick) of an element tree that is built from function components without hooks. */
function walk(node: ReactNode, out: { text: string[]; buttons: Array<{ text: string; onClick?: () => void; disabled?: boolean }> }): void {
  if (node === null || node === undefined || typeof node === 'boolean') return
  if (typeof node === 'string' || typeof node === 'number') {
    out.text.push(String(node))
    return
  }
  if (Array.isArray(node)) return node.forEach((n) => walk(n, out))
  if (!isValidElement(node)) return
  const el = node as ReactElement<{ children?: ReactNode; footer?: ReactNode; title?: ReactNode; onClick?: () => void; disabled?: boolean }>
  const sub = { text: [] as string[], buttons: [] as typeof out.buttons }
  walk(el.props.title, sub)
  walk(el.props.children, sub)
  if (typeof el.props.onClick === 'function') out.buttons.push({ text: sub.text.join(''), onClick: el.props.onClick, disabled: el.props.disabled })
  out.text.push(...sub.text)
  out.buttons.push(...sub.buttons)
  walk(el.props.footer, out)
}
function parts(node: ReactNode) {
  const out = { text: [] as string[], buttons: [] as Array<{ text: string; onClick?: () => void; disabled?: boolean }> }
  walk(node, out)
  return out
}

/** The text of every <button> in markup. */
const buttonsOf = (html: string): string[] => [...html.matchAll(/<button\b[^>]*>([\s\S]*?)<\/button>/g)].map((m) => m[1].replace(/<[^>]*>/g, ''))
/** Whether a <button> tag is off (the class "disabled:opacity-45" every button has does not count). */
const isOff = (tag: string): boolean => /\sdisabled(=|\s|>)/.test(tag.slice(0, tag.indexOf('>') + 1))
const buttonTag = (html: string, label: string): string => [...html.matchAll(/<button\b[^>]*>[\s\S]*?<\/button>/g)].map((m) => m[0]).find((b) => b.replace(/<[^>]*>/g, '').includes(label)) ?? ''

const view = async (r: QuantRentals | null, extra: { asking?: boolean; destroying?: string[]; dismissing?: string[] } = {}): Promise<string> => {
  const m = await fresh()
  return renderToStaticMarkup(
    createElement(m.RentalsCardView, { rentals: r, asking: extra.asking ?? false, destroying: extra.destroying ?? [], dismissing: extra.dismissing ?? [], onCheck: () => undefined, onDestroy: () => undefined, onDismiss: () => undefined })
  )
}

// What the side bar reads from the store: the same selectors, then the same view it renders.
const rail = async (r: QuantRentals | null): Promise<string> => {
  const m = await fresh()
  const { NavRailView } = await import('../src/renderer/src/components/shell/NavRail')
  const { TooltipProvider } = await import('../src/renderer/src/components/ui')
  m.useRentals.setState({ rentals: r })
  const s = m.useRentals.getState().rentals
  const props = { page: 'server' as const, setPage: () => undefined, waiting: 0, alive: m.rentalsAliveCount(s), unsettled: m.rentalsUnsettledCount(s), problems: s?.problems.length ?? 0 }
  return renderToStaticMarkup(createElement(TooltipProvider, null, createElement(NavRailView, props)))
}

// ---- the card ----

describe('Rented machines card: what is shown', () => {
  it('shows nothing when there is nothing to show', async () => {
    expect(await view(null)).toBe('')
    expect(await view(rentals())).toBe('')
    // being busy is not news
    expect(await view(rentals({ checking: true, checkedAt: 5 }))).toBe('')
  })

  it('a running rental: name, state in words, GPU, rate, since, caps, label, the text as it is, Check again, and no other button', async () => {
    const r = open()
    const html = await view(rentals({ open: [r] }))
    expect(html).toContain('Rented machines')
    expect(html).toContain('flux_dev')
    expect(html).toContain('Running')
    expect(html).toContain('RTX 5090')
    expect(html).toContain('$0.40 per hour')
    expect(html).toContain(`Since ${new Date(r.startedAt).toLocaleString()}`)
    expect(html).toContain('Spend cap $3.00')
    expect(html).toContain('Time limit 2 h')
    expect(html).toContain('mqo-rmm-job1-0a1b2c3d')
    expect(html).toContain(r.text)
    expect(buttonsOf(html)).toEqual(['Check again'])
    // not the danger tone
    expect(html).not.toContain('border-danger-border')
  })

  it('an alive rental (its run is over, the machine is still listed): danger tone, the machine numbers, Destroy it now, no dismiss', async () => {
    const r = alive()
    const html = await view(rentals({ open: [r] }))
    expect(html).toContain('Still running after its run ended')
    expect(html).toContain('border-danger-border bg-danger-bg')
    expect(html).toContain('text-danger-text')
    expect(html).toContain('Machine 123, running, $0.40 per hour')
    expect(html).toContain(r.text.replace(/&/g, '&amp;'))
    expect(buttonsOf(html)).toEqual(['Check again', 'Destroy it now'])
    expect(html).not.toContain('I checked the vast.ai console</button>')
  })

  it('a machine last seen alive, vast.ai not reachable just now: still the danger look and Destroy it now, no dismiss, and the badge', async () => {
    const text = 'vast.ai still listed instance 123 (mqo-rmm-job1-0a1b2c3d) when it last answered (2026-12-21 20:15). vast.ai could not be asked about it just now, so it may still cost money. Destroy it here or in the vast.ai console now: https://cloud.vast.ai/instances/'
    const r = rentals({ open: [alive({ text, checkedAt: 5 })], problems: ['Open rentals could not be checked fully (HTTP 500).'] })
    const html = await view(r)
    expect(html).toContain(text)
    expect(html).toContain('border-danger-border bg-danger-bg')
    expect(html).toContain('Machine 123, running, $0.40 per hour')
    expect(buttonsOf(html)).toEqual(['Check again', 'Destroy it now'])
    const bar = await rail(r)
    expect(bar).toContain('aria-label="Quantize, 1 rented machine is still running"')
    expect(bar).toContain('bg-danger-bg')
  })

  it('Destroy it now is there only when the main process allows it', async () => {
    const html = await view(rentals({ open: [alive({ canDestroy: false })] }))
    expect(buttonsOf(html)).toEqual(['Check again'])
  })

  it('a rental with two machines gets one destroy button per machine, with the number in it', async () => {
    const r = alive({ machines: [{ id: 11, status: 'running', dph: 0.4 }, { id: 12, status: null, dph: null }] })
    const html = await view(rentals({ open: [r] }))
    expect(buttonsOf(html)).toEqual(['Check again', 'Destroy machine 11 now', 'Destroy machine 12 now'])
    expect(html).toContain('Machine 11, running, $0.40 per hour')
    expect(html).toContain('Machine 12')
  })

  it('an unknown rental: the warning tone, the sentence as it is, I checked the vast.ai console, no destroy', async () => {
    const r = unknown()
    const html = await view(rentals({ open: [r] }))
    expect(html).toContain('Not known if it is gone')
    expect(html).toContain(r.text)
    expect(buttonsOf(html)).toEqual(['Check again', 'I checked the vast.ai console'])
    expect(html).not.toContain('Destroy')
    expect(html).not.toContain('border-danger-border')
  })

  it('an unchecked rental says so, and offers only Check again', async () => {
    const html = await view(rentals({ open: [open({ state: 'unchecked', text: 'It has not been checked in this session whether this machine is gone (x).' })] }))
    expect(html).toContain('Not checked yet')
    expect(buttonsOf(html)).toEqual(['Check again'])
  })

  it('names strangers with number and label and the sentence that another copy may own them, never with a destroy button', async () => {
    const html = await view(rentals({ strangers: [stranger(), stranger({ id: 778, label: 'mqo-rmm-x-11223344', status: null, dph: null })] }))
    expect(html).toContain('Machine 777, running, $0.55 per hour, label mqo-rmm-other-ffeeddcc')
    expect(html).toContain('Machine 778, label mqo-rmm-x-11223344')
    expect(html).toContain('Another copy of the app may own them')
    expect(html).not.toContain('Destroy')
    expect(buttonsOf(html)).toEqual(['Check again'])
  })

  it('shows the problems as they are, as warnings, also when they are all there is', async () => {
    const p = ['A record of a rented machine could not be read (bad). Check the vast.ai console: https://cloud.vast.ai/instances/', 'Open rentals could not be checked fully (x).']
    const html = await view(rentals({ problems: p }))
    for (const line of p) expect(html).toContain(line)
    expect((html.match(/border-danger-border bg-danger-bg/g) ?? []).length).toBe(2)
    expect(buttonsOf(html)).toEqual(['Check again'])
  })

  it('links the vast.ai console the way the other external links are opened', async () => {
    const html = await view(rentals({ open: [open()] }))
    expect(html).toMatch(/<a [^>]*href="https:\/\/cloud\.vast\.ai\/instances\/"[^>]*target="_blank"[^>]*rel="noreferrer"|<a [^>]*target="_blank"[^>]*href="https:\/\/cloud\.vast\.ai\/instances\/"/)
  })

  it('Check again is off while a check is going, and while the main process says it is checking', async () => {
    expect(isOff(buttonTag(await view(rentals({ open: [open()] }), { asking: true }), 'Check again'))).toBe(true)
    expect(isOff(buttonTag(await view(rentals({ open: [open()], checking: true })), 'Check again'))).toBe(true)
    expect(isOff(buttonTag(await view(rentals({ open: [open()] })), 'Check again'))).toBe(false)
  })

  it('a machine that is being destroyed shows that it is working, up to ten minutes, and its button is off', async () => {
    const m = await fresh()
    const html = renderToStaticMarkup(
      createElement(m.RentalsCardView, { rentals: rentals({ open: [alive()] }), asking: false, destroying: [m.machineKey('job1', 123)], dismissing: [], onCheck: () => undefined, onDestroy: () => undefined, onDismiss: () => undefined })
    )
    expect(html).toContain('Destroying the machine. This can take up to ten minutes.')
    expect(isOff(buttonTag(html, 'Destroy it now'))).toBe(true)
    expect(await view(rentals({ open: [alive()] }))).not.toContain('Destroying the machine')
  })

  it('no text of the card says rentals are not available', async () => {
    const html = await view(rentals({ open: [open(), alive({ id: 'j2' }), unknown({ id: 'j3' })], strangers: [stranger()], problems: ['x'] }))
    expect(html).not.toMatch(/not available|unavailable|Windows yet|WSL/i)
  })
})

describe('the confirmations', () => {
  it('Destroy it now names the machine number and the label, says it cannot be undone and that results on the machine are lost, and destroys only when confirmed', async () => {
    const m = await fresh()
    const onConfirm = vi.fn()
    const onOpenChange = vi.fn()
    const dlg = parts(m.DestroyDialog({ open: true, onOpenChange, machineId: 123, label: 'mqo-rmm-job1-0a1b2c3d', onConfirm }))
    const text = dlg.text.join(' ')
    expect(text).toContain('Destroy machine 123?')
    expect(text).toContain('machine 123 (mqo-rmm-job1-0a1b2c3d)')
    expect(text).toContain('cannot be undone')
    expect(text).toContain('results still on the machine are lost')
    const keep = dlg.buttons.find((b) => b.text === 'Keep it')
    const go = dlg.buttons.find((b) => b.text === 'Destroy it now')
    expect(keep && go).toBeTruthy()
    keep?.onClick?.()
    expect(onOpenChange).toHaveBeenCalledWith(false)
    expect(onConfirm).not.toHaveBeenCalled()
    go?.onClick?.()
    expect(onConfirm).toHaveBeenCalledTimes(1)
  })

  it('I checked the vast.ai console says that the app stops watching this rental, and closes it only when confirmed', async () => {
    const m = await fresh()
    const onConfirm = vi.fn()
    const onOpenChange = vi.fn()
    const dlg = parts(m.DismissDialog({ open: true, onOpenChange, label: 'mqo-rmm-job1-0a1b2c3d', onConfirm }))
    const text = dlg.text.join(' ')
    expect(text).toContain('The app stops watching this rental (mqo-rmm-job1-0a1b2c3d)')
    dlg.buttons.find((b) => b.text === 'Cancel')?.onClick?.()
    expect(onOpenChange).toHaveBeenCalledWith(false)
    expect(onConfirm).not.toHaveBeenCalled()
    dlg.buttons.find((b) => b.text === 'I checked the vast.ai console')?.onClick?.()
    expect(onConfirm).toHaveBeenCalledTimes(1)
  })

  it('the texts name what the user needs', async () => {
    const m = await fresh()
    expect(m.destroyConfirmText(5, 'mqo-x')).toBe('This destroys machine 5 (mqo-x) on vast.ai now. It cannot be undone, and results still on the machine are lost.')
    expect(m.dismissConfirmText('mqo-x')).toContain('stops watching this rental')
  })
})

// ---- the words, the badge ----

describe('state words and the side bar badge', () => {
  it('says each state in words, with the danger tone only for alive', async () => {
    const m = await fresh()
    expect(m.rentalStateLabel('running')).toBe('Running')
    expect(m.rentalStateLabel('alive')).toBe('Still running after its run ended')
    expect(m.rentalStateLabel('unknown')).toBe('Not known if it is gone')
    expect(m.rentalStateLabel('unchecked')).toBe('Not checked yet')
    expect(m.rentalStateTone('alive')).toBe('danger')
    expect(m.rentalStateTone('running')).not.toBe('danger')
    expect(m.rentalStateTone('unknown')).not.toBe('danger')
    expect(m.rentalStateTone('unchecked')).not.toBe('danger')
  })

  it('counts only the machines that are alive, and names them in the label of the entry', async () => {
    const m = await fresh()
    expect(m.rentalsAliveCount(null)).toBe(0)
    expect(m.rentalsAliveCount(rentals({ open: [open(), unknown(), open({ state: 'unchecked' })] }))).toBe(0)
    expect(m.rentalsAliveCount(rentals({ open: [open(), alive(), alive({ id: 'j2' })] }))).toBe(2)
    expect(m.quantizeNavLabel(0)).toBe('Quantize')
    expect(m.quantizeNavLabel(1)).toBe('Quantize, 1 rented machine is still running')
    expect(m.quantizeNavLabel(2)).toBe('Quantize, 2 rented machines are still running')
    expect(m.rentalsHaveNews(rentals())).toBe(false)
    expect(m.rentalsHaveNews(null)).toBe(false)
    expect(m.rentalsHaveNews(rentals({ open: [open()] }))).toBe(true)
    expect(m.rentalsHaveNews(rentals({ strangers: [stranger()] }))).toBe(true)
    expect(m.rentalsHaveNews(rentals({ problems: ['p'] }))).toBe(true)
  })

  it('the Quantize entry shows a danger badge and says so in its label while a machine is alive', async () => {
    const html = await rail(rentals({ open: [alive()] }))
    expect(html).toContain('aria-label="Quantize, 1 rented machine is still running"')
    expect(html).toContain('data-testid="rentals-badge"')
    expect(html).toContain('border-danger-border bg-danger-bg')
    // only one badge, on the Quantize entry
    expect((html.match(/data-testid="rentals-badge"/g) ?? []).length).toBe(1)
    expect(html.indexOf('data-testid="rentals-badge"')).toBeGreaterThan(html.indexOf('aria-label="Quantize, 1'))
    expect(html.indexOf('data-testid="rentals-badge"')).toBeLessThan(html.indexOf('aria-label="Sweep"'))
  })

  it('a warning badge with its own label for rentals that are not known to be gone and for problems; alive wins', async () => {
    // Old: no badge for these.
    const two = await rail(rentals({ open: [open(), unknown(), open({ id: 'j3', state: 'unchecked' })] }))
    expect(two).toContain('aria-label="Quantize, 2 rented machines are not known to be gone"')
    expect((two.match(/data-testid="rentals-badge"/g) ?? []).length).toBe(1)
    expect(two).toMatch(/data-testid="rentals-badge"[^>]*border-warn\/25[^>]*text-warn-text[^>]*>2</)
    expect(two).not.toContain('bg-danger-bg')
    expect(await rail(rentals({ open: [unknown()], problems: ['p'] }))).toContain('aria-label="Quantize, 1 rented machine is not known to be gone"')
    const p = await rail(rentals({ problems: ['A record could not be read.'] }))
    expect(p).toContain('aria-label="Quantize, a problem with the records of rented machines"')
    expect(p).toMatch(/data-testid="rentals-badge"[^>]*text-warn-text[^>]*>!</)
    const both = await rail(rentals({ open: [unknown(), alive({ id: 'j2' })], problems: ['p'] }))
    expect(both).toContain('aria-label="Quantize, 1 rented machine is still running"')
    expect(both).toMatch(/data-testid="rentals-badge"[^>]*bg-danger-bg[^>]*>1</)
    expect(both).not.toContain('text-warn-text')
  })

  it('no badge while everything is settled (running, strangers, nothing yet)', async () => {
    for (const r of [null, rentals(), rentals({ open: [open()], strangers: [stranger()] })]) {
      const html = await rail(r)
      expect(html).not.toContain('rentals-badge')
      expect(html).toContain('aria-label="Quantize"')
    }
  })
})

// ---- the store ----

describe('rentals store', () => {
  beforeEach(() => undefined)

  it('loads once and listens to quant:rentalsChanged, with no polling', async () => {
    vi.useFakeTimers()
    try {
      const m = await fresh()
      invoke.mockResolvedValue(rentals({ open: [open()] }))
      const off = m.useRentals.getState().init()
      await vi.advanceTimersByTimeAsync(1)
      expect(invoke).toHaveBeenCalledTimes(1)
      expect(invoke).toHaveBeenCalledWith('quant:rentals')
      expect(m.useRentals.getState().rentals?.open).toHaveLength(1)
      expect(handlers.has('quant:rentalsChanged')).toBe(true)
      // an hour passes: nothing asks again
      await vi.advanceTimersByTimeAsync(60 * 60 * 1000)
      expect(invoke).toHaveBeenCalledTimes(1)
      // an event replaces the state
      handlers.get('quant:rentalsChanged')?.(rentals({ open: [alive()] }))
      expect(m.useRentals.getState().rentals?.open[0].state).toBe('alive')
      off()
      expect(handlers.has('quant:rentalsChanged')).toBe(false)
    } finally {
      vi.useRealTimers()
    }
  })

  it('an event that comes while the first answer is out is newer than that answer', async () => {
    const m = await fresh()
    let answer: (r: QuantRentals) => void = () => undefined
    invoke.mockReturnValue(new Promise((r) => (answer = r)))
    m.useRentals.getState().init()
    handlers.get('quant:rentalsChanged')?.(rentals({ open: [alive()] }))
    answer(rentals())
    await flush()
    expect(m.useRentals.getState().rentals?.open).toHaveLength(1)
  })

  it('Check again asks vast.ai through quant:checkRentals and keeps the answer', async () => {
    const m = await fresh()
    invoke.mockResolvedValue(rentals({ open: [unknown()], checkedAt: 99 }))
    const p = m.useRentals.getState().check()
    expect(m.useRentals.getState().asking).toBe(true)
    await p
    expect(invoke).toHaveBeenCalledWith('quant:checkRentals')
    expect(m.useRentals.getState().asking).toBe(false)
    expect(m.useRentals.getState().rentals?.checkedAt).toBe(99)
  })

  it('Destroy it now sends the rental and the machine number, shows it is working until the answer, and keeps the new state', async () => {
    const m = await fresh()
    let answer: (v: unknown) => void = () => undefined
    invoke.mockReturnValue(new Promise((r) => (answer = r)))
    const p = m.useRentals.getState().destroy('job1', 123)
    expect(invoke).toHaveBeenCalledWith('quant:destroyRental', 'job1', 123)
    expect(m.useRentals.getState().destroying).toEqual([m.machineKey('job1', 123)])
    // a second click while it works sends nothing
    expect(await m.useRentals.getState().destroy('job1', 123)).toBe(false)
    expect(invoke).toHaveBeenCalledTimes(1)
    answer({ ok: true, message: 'Machine 123 is destroyed.', rentals: rentals() })
    expect(await p).toBe(true)
    expect(m.useRentals.getState().destroying).toEqual([])
    expect(m.useRentals.getState().rentals).toEqual(rentals())
  })

  it('a destroy that is refused or not confirmed ends the working state and says false', async () => {
    const m = await fresh()
    invoke.mockResolvedValueOnce({ ok: false, message: 'vast.ai did not confirm it.', rentals: rentals({ open: [alive()] }) })
    expect(await m.useRentals.getState().destroy('job1', 123)).toBe(false)
    expect(m.useRentals.getState().destroying).toEqual([])
    expect(m.useRentals.getState().rentals?.open[0].state).toBe('alive')
    invoke.mockRejectedValueOnce(new Error("Error invoking remote method 'quant:destroyRental': Error: The run is still going."))
    expect(await m.useRentals.getState().destroy('job1', 123)).toBe(false)
    expect(m.useRentals.getState().destroying).toEqual([])
  })

  it('I checked the vast.ai console sends the rental and keeps the answer', async () => {
    const m = await fresh()
    invoke.mockResolvedValue(rentals())
    expect(await m.useRentals.getState().dismiss('job1')).toBe(true)
    expect(invoke).toHaveBeenCalledWith('quant:dismissRental', 'job1')
    expect(m.useRentals.getState().rentals).toEqual(rentals())
    expect(m.useRentals.getState().dismissing).toEqual([])
    invoke.mockRejectedValueOnce(new Error('Its machine is still listed.'))
    expect(await m.useRentals.getState().dismiss('job1')).toBe(false)
    expect(m.useRentals.getState().dismissing).toEqual([])
  })
})

// ---- the rental controls are on ----

describe('the rental controls of the Measure form are on', () => {
  const keys = (): QuantKeysStatus => ({
    encryptionAvailable: true,
    set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
    from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
    envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
    appUnreadable: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false },
    sshKey: { exists: false, publicKey: null, fingerprint: null }
  })

  it('the switch is gone from the library', async () => {
    const lib = (await fresh()) as unknown as Record<string, unknown>
    for (const name of ['VAST_RENTALS_ON', 'VAST_OFF_TEXT', 'vastOffReason']) expect(lib[name], name).toBeUndefined()
  })

  it('the rental can be picked and the Rental card is not disabled and has no "off" text', async () => {
    await fresh()
    const vast = await import('../src/renderer/src/components/quant/VastCards')
    const where = renderToStaticMarkup(createElement(vast.WhereCard))
    expect(where).toContain('Rented GPU (vast.ai)')
    expect(where).not.toContain('aria-disabled')
    expect(where).not.toContain('cursor-not-allowed')
    expect(where).not.toMatch(/not available|WSL/i)
    const rental = renderToStaticMarkup(createElement(vast.RentalCard))
    expect(rental).not.toContain('<fieldset')
    expect(rental).not.toContain('opacity-60')
    expect(rental).not.toMatch(/not available|Windows yet/i)
    for (const label of ['Check price', 'Spend cap (USD)', 'Time cap (hours)']) expect(rental).toContain(label)
  })

  it('the start confirmation says when the app destroys the machine and what can still go wrong, and keeps the price and cap facts', async () => {
    await fresh()
    const vast = await import('../src/renderer/src/components/quant/VastCards')
    const lib = await import('../src/renderer/src/lib/quantVast')
    const rental = renderToStaticMarkup(createElement(vast.RentalCard))
    expect(lib.RENTAL_END_NOTE).toBe(
      'The app destroys the machine when the run ends, when you cancel and when you close the app. If vast.ai or this PC’s connection fails at that moment, a machine can keep running until its time limit, so look at the vast.ai console after a run that ended badly.'
    )
    expect(rental).toContain(lib.RENTAL_END_NOTE)
    expect(rental).toContain('Rent and spend up to $')
    expect(rental).toContain('plus traffic.')
    // the note comes before the checkbox that confirms it
    expect(rental.indexOf(lib.RENTAL_END_NOTE)).toBeLessThan(rental.indexOf('Rent and spend up to'))
  })

  it('Check again of a finished run is not held off any more', async () => {
    const m = await fresh()
    const vast = await import('../src/renderer/src/components/quant/VastCards')
    const job: QuantMeasureJob = {
      id: 'm1',
      kind: 'measure',
      request: null as never,
      status: 'error',
      stage: 'destroy',
      createdAt: 1,
      finishedAt: 2,
      progress: null,
      error: 'Rental not confirmed destroyed: unknown',
      runDir: null,
      captureBytes: null,
      reportId: null,
      rental: { offer: null, instanceId: 5, label: 'mqo-rmm-m1-aabbccdd', rate: 0.4, rentedAt: 1, spentUsd: 0.1, destroyed: false, uploads: [] }
    }
    const html = renderToStaticMarkup(createElement(vast.VastRunDetails, { job, active: false }))
    expect(html).toContain('Not confirmed destroyed: check the vast.ai console for mqo-rmm-m1-aabbccdd')
    const tag = buttonTag(html, 'Check again')
    expect(tag).not.toBe('')
    expect(isOff(tag)).toBe(false)
    expect(tag).not.toContain('title=')
    expect(m.machineKey('a', 1)).toBe('a:1')
  })

  it('the SSH key buttons of Settings work: Create is on, Add needs the vast.ai key and the SSH key', async () => {
    const m = await fresh()
    const { CloudKeysCard } = await import('../src/renderer/src/components/settings/CloudKeysCard')
    const html = renderToStaticMarkup(createElement(CloudKeysCard))
    expect(isOff(buttonTag(html, 'Create'))).toBe(false)
    expect(buttonTag(html, 'Create')).not.toContain('title=')
    expect(html).not.toMatch(/not available|Windows yet|WSL/i)
    const withKey = { ...keys(), sshKey: { exists: true, publicKey: 'ssh-ed25519 AAAA test', fingerprint: 'SHA256:abc' } }
    expect(m.canAddSshKey(withKey, false)).toBe(true)
    expect(m.canAddSshKey(withKey, true)).toBe(false)
    expect(m.canAddSshKey(keys(), false)).toBe(false)
    expect(m.canAddSshKey({ ...withKey, set: { VAST_API_KEY: false, HF_TOKEN: false, CIVITAI_TOKEN: false } }, false)).toBe(false)
    expect(m.canAddSshKey(null, false)).toBe(false)
  })

  it('a measurement set to rent is no longer held back by a switch: its start reason is the form’s own', async () => {
    await fresh()
    const { useMeasure } = await import('../src/renderer/src/stores/quantMeasure')
    useMeasure.getState().patchForm({ target: 'vast' })
    const reason = useMeasure.getState().startReason()
    expect(reason ?? '').not.toMatch(/not available|Windows yet/i)
  })

  it('the one-time note says rentals before 0.27.0 are not known to this version', async () => {
    await fresh()
    const { EARLIER_RENTALS_NOTE } = await import('../src/renderer/src/lib/quantNotes')
    expect(EARLIER_RENTALS_NOTE).toBe('Rentals started by versions before 0.27.0 (under WSL) are not known to this version. Look at your vast.ai console once and destroy any you no longer need.')
    expect(EARLIER_RENTALS_NOTE).not.toContain('are not checked by this version')
  })
})
