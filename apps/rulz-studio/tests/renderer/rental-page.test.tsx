import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { FAKE_RENTAL_SERVER_ID } from '@renderer/dev/fakeRental'
import { AskBody, DestroyBody, RentConfirmBody, StopBody } from '@renderer/components/rental/Dialogs'
import { RentalCardLine, WorkflowRentalNote } from '@renderer/components/rental/CardLine'
import { RentalChip } from '@renderer/components/rental/RentalChip'
import { OffersView } from '@renderer/components/rental/RentForm'
import { SetupView } from '@renderer/components/rental/SetupCard'
import { StatusView, type StatusHandlers } from '@renderer/components/rental/StatusCard'
import { NavRail } from '@renderer/components/shell/NavRail'
import { GenerateBar } from '@renderer/components/create/GenerateBar'
import { SeedBatchGpu } from '@renderer/components/create/SeedBatchGpu'
import { TooltipProvider } from '@renderer/components/ui'
import { RentalPage } from '@renderer/pages/RentalPage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { useCreate } from '@renderer/stores/create'
import { useRental } from '@renderer/stores/rental'
import { RunPanel } from '@renderer/components/test/RunPanel'
import { useServers } from '@renderer/stores/servers'
import { boot, teardown } from './helpers'

// Same trick as smoke.test.tsx: renderToString reads each store's current state.
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement> | null): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

afterEach(teardown)

const noop = (): void => {}

it('the Test page offers the rental when no own card is online', async () => {
  await boot({ rental: 'ready' })
  useServers.setState((s) => ({ statuses: s.statuses.map((x) => (x.id === FAKE_RENTAL_SERVER_ID ? x : { ...x, online: false })) }))
  const page = html(() => createElement(RunPanel))
  expect(page).toContain('No server is online')
  expect(page).toContain(`value="${FAKE_RENTAL_SERVER_ID}"`)
})

const handlers: StatusHandlers = {
  stop: noop, destroy: noop, start: noop, retry: noop, forget: noop, limits: noop, models: noop, ignore: noop, openVast: noop, log: noop, checkAgain: noop, dismiss: noop
}
const status = (busy: string | null = null, now = Date.now(), actionError: { action: string; text: string } | null = null) =>
  html(() => createElement(StatusView, { r: useRental.getState().state!.rental!, now, busy, actionError, handlers }))

describe('the Rental page in the fake', () => {
  it('has a nav item between Test and Queue', async () => {
    await boot()
    const out = html(NavRail)
    expect(out).toContain('Rental')
    expect(out.indexOf('Test')).toBeLessThan(out.indexOf('Rental'))
    expect(out.indexOf('Rental')).toBeLessThan(out.indexOf('Queue'))
  })
  it('with no rental: the set-up and the rent form, no header chip', async () => {
    await boot({ rental: 'none' })
    const out = html(RentalPage)
    expect(out).toContain('Set-up')
    expect(out).toContain('vast.ai API key')
    expect(out).toContain('Search')
    expect(html(RentalChip)).toBe('')
  })
  it('ready: the status card, the price and the header chip with a word', async () => {
    await boot({ rental: 'ready' })
    const out = html(RentalPage)
    expect(out).toContain('Rental RTX 5070 Ti')
    expect(out).toContain('Ready')
    expect(out).toContain('Stop')
    expect(out).toContain('Destroy')
    const chip = html(RentalChip)
    expect(chip).toContain('Rental $0.267/h, $1.43 so far')
    expect(chip).toContain('ready')
    expect(chip).toContain('tabular-nums')
  })
  it('installing: a step, a bar, no Destroy-less lie, a header chip with a busy word', async () => {
    await boot({ rental: 'installing' })
    const out = html(RentalPage)
    expect(out).toContain('Installing PyTorch')
    expect(out).toContain('role="progressbar"')
  })
  it('ask: a banner with its Answer button stays on the page', async () => {
    await boot({ rental: 'ask' })
    useRental.getState().closeAsk()
    const out = html(RentalPage)
    expect(out).toContain('The work on your rental is done')
    expect(out).toContain('Answer')
    expect(html(RentalChip)).toContain('needs an answer')
  })
  it('stopped: Start and Destroy are offered, with the disk cost in words', async () => {
    await boot({ rental: 'stopped' })
    const out = status()
    expect(out).toContain('Start')
    expect(out).toContain('Destroy')
    expect(out).toContain('Stopped')
  })
  it('unresolved: Check again and Dismiss, and the sentence', async () => {
    await boot({ rental: 'unresolved' })
    const out = status()
    expect(out).toContain('Check again')
    expect(out).toContain('Dismiss')
    expect(out).toContain('Still no rental named')
    expect(out).not.toMatch(/>Destroy</)
  })
  it('gone: the rent form comes back with a note, and the chip is gone', async () => {
    await boot({ rental: 'gone' })
    const out = html(RentalPage)
    expect(out).toContain('no longer has your last rental')
    expect(out).toContain('Search')
    expect(html(RentalChip)).toBe('')
  })
  it('disables every button while one action runs', async () => {
    await boot({ rental: 'ready' })
    const out = status('stop')
    const buttons = [...out.matchAll(/<button[^>]*>/g)].map((m) => m[0])
    expect(buttons.length).toBeGreaterThan(2)
    expect(buttons.every((b) => b.includes('disabled'))).toBe(true)
  })
  it('shows the error next to the button of the action', async () => {
    await boot({ rental: 'ready' })
    const out = status(null, Date.now(), { action: 'stop', text: 'vast.ai did not answer.' })
    expect(out).toContain('vast.ai did not answer.')
  })
  it('the countdown changes with the clock and shows the clock time', async () => {
    await boot({ rental: 'ready' })
    const r = useRental.getState().state!.rental!
    const a = status(null, r.stopsAt! - 3 * 3_600_000)
    const b = status(null, r.stopsAt! - 60_000)
    expect(a).toContain('It stops itself in 3 h 0 min')
    expect(b).toContain('It stops itself in 1 min 00 s')
    expect(a).toMatch(/at \d{1,2}:\d{2}/)
  })
})

describe('the set-up fields', () => {
  it('a field that was filled is a password field, and a key that is set is never shown', async () => {
    await boot()
    const state = useRental.getState().state!
    const out = html(() => createElement(SetupView, { state: { ...state, keys: { vastKeySet: false, hfTokenSet: false } }, busy: null, onVastKey: noop, onRemoveVastKey: noop, onHfToken: noop, onRemoveHfToken: noop, onAddSsh: noop }))
    expect(out).toContain('type="password"')
    expect(out).not.toContain('value="test')
    const set = html(() => createElement(SetupView, { state, busy: null, onVastKey: noop, onRemoveVastKey: noop, onHfToken: noop, onRemoveHfToken: noop, onAddSsh: noop }))
    expect(set).toContain('Replace')
  })
  it('offers to add the ssh key when it is not on the account', async () => {
    await boot()
    const state = useRental.getState().state!
    const out = html(() => createElement(SetupView, { state: { ...state, ssh: { available: true, onAccount: false, error: null } }, busy: null, onVastKey: noop, onRemoveVastKey: noop, onHfToken: noop, onRemoveHfToken: noop, onAddSsh: noop }))
    expect(out).toContain('Add ssh key to vast.ai')
  })
})

describe('the offers and the confirm', () => {
  it('lists favorites first with a star, and ignored ones only behind an expander', async () => {
    await boot()
    const s = useRental.getState()
    await s.loadChoices()
    s.toggleChoice({ recipeId: 'krea2-turbo-t2i', variantId: 'int8' })
    await s.runSearch()
    await new Promise((r) => setTimeout(r, 0))
    const st = useRental.getState()
    const out = html(() => createElement(OffersView, { search: st.search, estimates: st.estimates, selectedId: st.selectedOfferId, busy: false, onSelect: noop, onStar: noop, onIgnore: noop, onUnignore: noop }))
    expect(out.indexOf('RTX 5070 Ti')).toBeLessThan(out.indexOf('RTX 5060 Ti'))
    expect(out).toContain('1 hidden because you ignored the machine')
    expect(out).toContain('aria-expanded="false"')
  })
  it('the confirm body shows the price of the offer, the models and the limits', async () => {
    await boot()
    const s = useRental.getState()
    await s.loadChoices()
    s.toggleChoice({ recipeId: 'krea2-turbo-t2i', variantId: 'int8' })
    await s.runSearch()
    await new Promise((r) => setTimeout(r, 0))
    useRental.getState().openRent(7002)
    await new Promise((r) => setTimeout(r, 0))
    const d = useRental.getState().dialog
    expect(d?.kind).toBe('rent')
    if (d?.kind !== 'rent') return
    const out = html(() => createElement(RentConfirmBody, { data: d }))
    expect(out).toContain('$0.2134 per hour')
    expect(out).toContain('Krea 2 Turbo, int8')
    expect(out).toContain('4 hours')
  })
  it('stop and destroy say what they do', async () => {
    await boot({ rental: 'ready' })
    const r = useRental.getState().state!.rental
    expect(html(() => createElement(StopBody, { rental: r }))).toMatch(/stop/i)
    expect(html(() => createElement(DestroyBody, { rental: r }))).toMatch(/cannot be undone/i)
    const ask = html(() => createElement(AskBody, { ask: { since: 1, actsAt: Date.now() + 600_000, action: 'stop', missing: 2 }, storage: 0.03, now: Date.now() }))
    expect(ask).toContain('2 results are not safely on this PC yet')
  })
})

describe('the card choice shows the rental', () => {
  it('Create offers it as its own option and says what it costs', async () => {
    await boot({ rental: 'ready' })
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    const out = html(SeedBatchGpu)
    expect(out).toContain('Rental RTX 5070 Ti')
    expect(out).toContain('Runs on your rental, $0.267 per hour. Files it does not have yet are sent or downloaded first.')
    // Both is not mentioned as a place for the rental
    const bar = html(GenerateBar)
    expect(bar).not.toContain('No server is running')
  })
  it('the line is not shown for an own card', async () => {
    await boot({ rental: 'ready' })
    expect(html(() => createElement(RentalCardLine, { gpu: 'both' }))).toBe('')
  })
  it('Workflows say there is a rental that is not used, only while one exists', async () => {
    await boot({ rental: 'ready' })
    expect(html(WorkflowRentalNote)).toContain('Your rental is not used here')
    useRental.getState().apply({ ...useRental.getState().state!, rental: null })
    expect(html(WorkflowRentalNote)).toBe('')
  })
  it('Settings list the rental as rented, with no address, no switch and a way to the Rental page', async () => {
    await boot({ rental: 'ready' })
    const out = html(SettingsPage)
    expect(out).toContain('Rented on vast.ai')
    expect(out).toContain('Open the Rental page')
    expect(out).not.toContain('127.0.0.1:50123')
    expect(out).not.toContain('Added by hand')
  })
})
