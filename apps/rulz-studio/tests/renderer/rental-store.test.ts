import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { FAKE_RENTAL_LABEL, FAKE_RENTAL_SERVER_ID } from '@renderer/dev/fakeRental'
import { cardView, effectiveGpu, gpuOptions, onlineServerIds, relevantChecks, serverSummary } from '@renderer/lib/create'
import { headerText, pickTotals, perHour, rentalAlive } from '@renderer/lib/rental'
import { effectiveCard } from '@renderer/lib/test-spec'
import { missingNodeLines } from '@renderer/lib/workflows'
import { limitLines } from '@renderer/components/rental/StatusCard'
import { RENTAL_GONE_MESSAGE } from '@renderer/stores/cards'
import { useApp } from '@renderer/stores/app'
import { startEvents } from '@renderer/stores/events'
import { useCreate } from '@renderer/stores/create'
import { useEdit } from '@renderer/stores/edit'
import { useRental } from '@renderer/stores/rental'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
let stopEvents: (() => void) | null = null
const rental = () => useRental.getState()
const fakeR = () => h.fake.fake.rental
const flush = async (): Promise<void> => {
  for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0))
}

/** Picks the first model, searches, and returns the offer with this id. */
async function searchFor(offerId: number): Promise<void> {
  await rental().loadChoices()
  rental().toggleChoice({ recipeId: 'krea2-turbo-t2i', variantId: 'int8' })
  await rental().runSearch()
  await flush()
  expect(rental().search.result?.offers.some((o) => o.id === offerId)).toBe(true)
  rental().selectOffer(offerId)
}

/** The fake with the main process's events listened to, as the app does after it started. */
async function bootWithEvents(opts: Parameters<typeof boot>[0] = {}): Promise<Harness> {
  const harness = await boot(opts)
  stopEvents = startEvents()
  return harness
}

afterEach(() => {
  stopEvents?.()
  stopEvents = null
  teardown()
})

describe('the models and their sizes', () => {
  beforeEach(async () => {
    h = await bootWithEvents()
  })
  it('counts a file two models share once', async () => {
    await rental().loadChoices()
    const infos = rental().choices
    const int8 = { recipeId: 'krea2-turbo-t2i', variantId: 'int8' }
    const nvfp4 = { recipeId: 'krea2-turbo-t2i', variantId: 'nvfp4' }
    const a = pickTotals(infos, [int8])
    const both = pickTotals(infos, [int8, nvfp4])
    // int8 = 15 GB own + 9.3 GB shared; nvfp4 = 8 GB own + the same 9.3 GB
    expect(a.bytes).toBeCloseTo(24.3e9, -6)
    expect(both.bytes).toBeCloseTo(32.3e9, -6)
    expect(both.bytes).toBeLessThan(a.bytes + pickTotals(infos, [nvfp4]).bytes)
    expect(both.files).toBe(4)
  })
  it('knows a gated model needs the Hugging Face token', async () => {
    await rental().loadChoices()
    const t = pickTotals(rental().choices, [{ recipeId: 'ideogram-4.6-t2i', variantId: 'base' }])
    expect(t.gated).toBe(true)
  })
  it('a model that is not offered any more is not kept ticked', async () => {
    rental().toggleChoice({ recipeId: 'gone-recipe', variantId: 'x' })
    expect(rental().picked).toHaveLength(1)
    await rental().loadChoices()
    expect(rental().picked).toHaveLength(0)
  })
  it('changing the models clears the offers found for the other ones', async () => {
    await searchFor(7001)
    expect(rental().search.status).toBe('done')
    rental().toggleChoice({ recipeId: 'qwen21-turbo-t2i', variantId: 'turbo' })
    expect(rental().search.status).toBe('idle')
    expect(rental().search.result).toBeNull()
    expect(rental().selectedOfferId).toBeNull()
  })
})

describe('searching and renting', () => {
  beforeEach(async () => {
    h = await bootWithEvents()
  })
  it('does not search by itself and never asks 64 estimates at once', async () => {
    await rental().loadChoices()
    rental().toggleChoice({ recipeId: 'krea2-turbo-t2i', variantId: 'int8' })
    rental().setFilter({ minReliability: 0.9 })
    await flush()
    expect(fakeR().state.searches).toHaveLength(0)
    await rental().runSearch()
    await flush()
    expect(fakeR().state.searches).toHaveLength(1)
    expect(fakeR().state.estimates.length).toBeLessThanOrEqual(6)
  })
  it('a search without a model is refused with a sentence and sends nothing', async () => {
    await rental().runSearch()
    expect(fakeR().state.searches).toHaveLength(0)
    expect(h.errors).toHaveLength(1)
  })
  it('shows favorites first and keeps ignored machines in a hidden list', async () => {
    // the fake starts with one ignored machine (11099)
    await searchFor(7001)
    const r = rental().search.result!
    expect(r.hidden.map((o) => o.machineId)).toContain(11099)
    expect(r.offers.map((o) => o.machineId)).not.toContain(11099)
    // unignoring brings its offer back among the shown ones
    await rental().unignoreOffer(r.hidden[0])
    expect(rental().search.result!.offers.map((o) => o.machineId)).toContain(11099)
    expect(rental().search.result!.hidden).toHaveLength(0)
  })
  it('ignoring an offer moves it to the hidden list', async () => {
    await searchFor(7003)
    const offer = rental().search.result!.offers.find((o) => o.id === 7003)!
    await rental().ignoreOffer(offer)
    expect(rental().search.result!.offers.some((o) => o.id === 7003)).toBe(false)
    expect(rental().search.result!.hidden.some((o) => o.id === 7003)).toBe(true)
    expect(rental().selectedOfferId).not.toBe(7003)
  })
  it('rents nothing before the confirm, and sends the price the dialog showed', async () => {
    await searchFor(7002)
    rental().openRent(7002)
    // the question is open: still nothing rented, and Rent cannot be confirmed before the estimate came
    expect(fakeR().state.rents).toHaveLength(0)
    await rental().confirmRent()
    expect(fakeR().state.rents).toHaveLength(0)
    await flush()
    const d = rental().dialog
    expect(d?.kind).toBe('rent')
    // the price on the dialog is the offer's, rounded up, never below
    expect(perHour(0.2134)).toBe('$0.2134')
    await rental().confirmRent()
    expect(fakeR().state.rents).toHaveLength(1)
    const sent = fakeR().state.rents[0]
    expect(sent.offerId).toBe(7002)
    // exactly the unrounded price: a rounded-up one would be refused as a rise, a rounded-down one would hide money
    expect(sent.shownDollarsPerHour).toBe(0.2134)
    expect(sent.choices).toEqual([{ recipeId: 'krea2-turbo-t2i', variantId: 'int8' }])
    expect(rental().dialog).toBeNull()
    expect(rental().state?.rental?.phase).toBe('starting')
  })
  it('the dialog keeps what was on the page when it opened, also when the page changes under it', async () => {
    await searchFor(7002)
    rental().openRent(7002)
    await flush()
    rental().setLimits({ hours: 9, dollars: 50 })
    rental().setFilter({ minReliability: 0.5 })
    await rental().confirmRent()
    const sent = fakeR().state.rents[0]
    expect(sent.limits).toEqual({ hours: 4, dollars: 5 })
    expect(sent.filter.minReliability).not.toBe(0.5)
  })
  it('a refused rent shows the sentence and the page goes on', async () => {
    await searchFor(7002)
    rental().openRent(7002)
    await flush()
    fakeR().state.fail['rental.rent'] = 'The price rose from $0.213 to $0.30 per hour. Nothing was rented. Search again.'
    await rental().confirmRent()
    expect(rental().actionError).toMatchObject({ action: 'rent' })
    expect(rental().actionError?.text).toContain('Nothing was rented')
    expect(rental().busy).toBeNull()
    expect(h.errors).toHaveLength(1)
  })
  it('cannot open a rent dialog while a rental is there', async () => {
    await searchFor(7002)
    fakeR().setScenario('ready')
    rental().apply(await (await import('@renderer/lib/api')).api().rental.state())
    rental().openRent(7002)
    expect(rental().dialog).toBeNull()
  })
})

describe('keys', () => {
  beforeEach(async () => {
    h = await bootWithEvents()
  })
  it('never ends up in the store, and only the call names are logged', async () => {
    const secret = 'test-vast-key-9f3a'
    const token = 'test-hf-token-77c1'
    await rental().saveVastKey(secret)
    await rental().saveHfToken(token)
    expect(fakeR().state.received.vastKeys).toEqual([secret])
    expect(fakeR().state.received.hfTokens).toEqual([token])
    const everything = JSON.stringify(useRental.getState())
    expect(everything).not.toContain(secret)
    expect(everything).not.toContain(token)
    expect(JSON.stringify(h.fake.fake.state.calls)).not.toContain(secret)
    expect(JSON.stringify(fakeR().state.calls)).not.toContain(token)
    // what the page keeps is only that one is set
    expect(rental().state?.keys).toEqual({ vastKeySet: true, hfTokenSet: true })
  })
  it('removing the key while a rental is bound shows the sentence of the main process', async () => {
    fakeR().setScenario('ready')
    expect(await rental().saveVastKey('')).toBe(false)
    expect(h.errors[0]).toMatch(/needs the key/)
  })
})

describe('stop and destroy', () => {
  beforeEach(async () => {
    h = await bootWithEvents({ rental: 'ready' })
  })
  it('stops without force first, and asks again only after the second confirm', async () => {
    fakeR().state.openJobs = 1
    rental().openDialog('stop')
    await rental().confirmStop()
    expect(fakeR().state.stops).toEqual([false])
    expect(rental().dialog).toMatchObject({ kind: 'force', action: 'stop' })
    expect(rental().state?.rental?.phase).toBe('ready')
    await rental().confirmForce()
    expect(fakeR().state.stops).toEqual([false, true])
    expect(rental().state?.rental?.phase).toBe('stopped')
    expect(rental().dialog).toBeNull()
  })
  it('an error that is not a question about "anyway" is only shown', async () => {
    fakeR().state.fail['rental.stop'] = 'vast.ai did not answer. Try again in a minute.'
    rental().openDialog('stop')
    await rental().confirmStop()
    expect(fakeR().state.calls.filter((c) => c === 'rental.stop')).toHaveLength(1)
    expect(fakeR().state.stops).toEqual([])
    expect(rental().dialog?.kind).not.toBe('force')
    expect(rental().actionError?.text).toContain('did not answer')
  })
  it('destroy has its own confirm, then force only after a second one', async () => {
    fakeR().state.missingResults = 2
    rental().openDialog('destroy')
    expect(fakeR().state.destroys).toHaveLength(0)
    await rental().confirmDestroy()
    expect(fakeR().state.destroys).toEqual([{ label: FAKE_RENTAL_LABEL, force: false }])
    expect(rental().dialog).toMatchObject({ kind: 'force', action: 'destroy', label: FAKE_RENTAL_LABEL })
    expect(rental().dialog && 'message' in rental().dialog!).toBe(true)
    await rental().confirmForce()
    expect(fakeR().state.destroys[1]).toEqual({ label: FAKE_RENTAL_LABEL, force: true })
    expect(rental().state?.rental).toBeNull()
  })
  it('destroy passes the label the question was opened for, also when the rental changed under the open dialog', async () => {
    rental().openDialog('destroy')
    // the state changes under the open dialog: another rental now has the page (as after a re-rent)
    const other = { ...fakeR().state.rental!, label: 'rulz-studio-other' }
    fakeR().state.rental = other
    fakeR().emit()
    expect(rental().state?.rental?.label).toBe('rulz-studio-other')
    await rental().confirmDestroy()
    // the call carries the old label, so the main process refuses it instead of destroying a rental nobody confirmed
    expect(fakeR().state.destroys).toEqual([{ label: FAKE_RENTAL_LABEL, force: false }])
    expect(fakeR().state.rental?.label).toBe('rulz-studio-other')
    expect(rental().actionError?.text).toMatch(/not the rental that was confirmed/)
  })
  it('one action at a time: a second one while the first runs is ignored', async () => {
    rental().openDialog('stop')
    const first = rental().confirmStop()
    void rental().confirmStop()
    await first
    await flush()
    expect(fakeR().state.stops).toHaveLength(1)
  })
})

describe('the question when the work is done', () => {
  beforeEach(async () => {
    h = await bootWithEvents({ rental: 'ready' })
  })
  it('opens once for one ask, on any page, and stays as a banner after it was closed', async () => {
    expect(rental().askOpen).toBe(false)
    fakeR().setScenario('ask')
    expect(rental().askOpen).toBe(true)
    const since = rental().state!.rental!.ask!.since
    rental().closeAsk()
    expect(rental().askOpen).toBe(false)
    // the same ask comes again with every update: it does not open again
    fakeR().emit()
    fakeR().emit()
    expect(rental().askOpen).toBe(false)
    expect(rental().state!.rental!.ask!.since).toBe(since)
    // the banner can open it again
    rental().openAsk()
    expect(rental().askOpen).toBe(true)
    // a new ask opens again
    rental().closeAsk()
    fakeR().state.rental = { ...fakeR().state.rental!, ask: { ...fakeR().state.rental!.ask!, since: since + 5000 } }
    fakeR().emit()
    expect(rental().askOpen).toBe(true)
  })
  it('closes by itself when the ask is gone', async () => {
    fakeR().setScenario('ask')
    expect(rental().askOpen).toBe(true)
    await rental().askKeep()
    expect(rental().state!.rental!.ask).toBeNull()
    expect(rental().askOpen).toBe(false)
  })
})

describe('the clock and the cost', () => {
  it('counts down to the stop and shows the clock time of it', async () => {
    h = await bootWithEvents({ rental: 'ready' })
    const r = rental().state!.rental!
    const t0 = r.stopsAt! - 3 * 3_600_000
    const a = limitLines(r, t0)!
    const b = limitLines(r, t0 + 60 * 60_000)!
    expect(a.left).toBe('It stops itself in 3 h 0 min')
    expect(b.left).toBe('It stops itself in 2 h 0 min')
    expect(limitLines(r, r.stopsAt! + 1)!.left).toBe('It is being stopped now')
    expect(a.at).toBe(b.at)
    expect(a.at).toMatch(/\d{1,2}:\d{2}/)
  })
  it('the header says the price and the cost so far, with a word for the state', async () => {
    h = await bootWithEvents({ rental: 'ready' })
    expect(headerText(rental().state!.rental!)).toBe('Rental $0.267/h, $1.43 so far')
    fakeR().setScenario('ask')
    expect(headerText(rental().state!.rental!)).toContain('Rental $0.267/h')
  })
})

describe('the rental as a card', () => {
  beforeEach(async () => {
    h = await bootWithEvents({ rental: 'ready' })
  })
  const ids = (): string[] => cardView(useServers.getState().servers, useServers.getState().statuses, 'both', rental().state?.rental ?? null).options.map((o) => o.value)

  it('is a server of its own kind in the list while ready', () => {
    const s = useServers.getState().servers.find((x) => x.id === FAKE_RENTAL_SERVER_ID)
    expect(s?.source).toBe('rental')
    expect(s?.name).toBe('Rental RTX 5070 Ti')
  })
  it('Both means the own cards only', () => {
    const { servers, statuses } = useServers.getState()
    const own = servers.filter((s) => s.source !== 'rental')
    expect(onlineServerIds(servers, statuses)).toEqual(own.map((s) => s.id))
    expect(onlineServerIds(servers, statuses)).not.toContain(FAKE_RENTAL_SERVER_ID)
    expect(serverSummary(servers, statuses).text).toBe('2 of 2 servers running')
    const checks = [
      { serverId: own[0].id, ok: true, missingNodes: [], missingModels: [], badValues: [] },
      { serverId: FAKE_RENTAL_SERVER_ID, ok: false, missingNodes: [], missingModels: [{ folder: 'a', file: 'b' }], badValues: [] }
    ]
    expect(relevantChecks(checks, 'both').map((c) => c.serverId)).toEqual([own[0].id])
    expect(relevantChecks(checks, FAKE_RENTAL_SERVER_ID).map((c) => c.serverId)).toEqual([FAKE_RENTAL_SERVER_ID])
  })
  it('is its own option after the own cards, named after the server', () => {
    expect(ids()).toEqual(['both', ...useServers.getState().servers.filter((s) => s.source !== 'rental').map((s) => s.id), FAKE_RENTAL_SERVER_ID])
    const labels = gpuOptions(useServers.getState().servers, useServers.getState().statuses).map((o) => o.label)
    expect(labels[labels.length - 1]).toBe('Rental RTX 5070 Ti')
  })
  it('is offered also when no own card is online', async () => {
    for (const s of h.fake.fake.state.servers.filter((x) => x.source !== 'rental')) h.fake.fake.setOnline(s.id, false)
    await useServers.getState().load()
    const view = cardView(useServers.getState().servers, useServers.getState().statuses, FAKE_RENTAL_SERVER_ID, rental().state!.rental)
    expect(view.effective).toBe(FAKE_RENTAL_SERVER_ID)
    expect(view.hasTarget).toBe(true)
    expect(view.options.map((o) => o.value)).toContain(FAKE_RENTAL_SERVER_ID)
  })
  it('a rental that is only away stays chosen and Generate stays possible', async () => {
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    fakeR().setScenario('lost')
    await flush()
    expect(useCreate.getState().gpu).toBe(FAKE_RENTAL_SERVER_ID)
    expect(h.infos).not.toContain(RENTAL_GONE_MESSAGE)
    const view = cardView(useServers.getState().servers, useServers.getState().statuses, FAKE_RENTAL_SERVER_ID, rental().state!.rental)
    expect(view.effective).toBe(FAKE_RENTAL_SERVER_ID)
    expect(view.hasTarget).toBe(true)
    // and the job is sent to the rental, not to the own cards
    expect(await useCreate.getState().generate()).toBe(true)
    expect(h.fake.fake.state.submitted.at(-1)?.gpu).toBe(FAKE_RENTAL_SERVER_ID)
  })
  it('a rental that is stopped, destroyed or gone resets every page with a message, never silently to an own card', async () => {
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    useEdit.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    useVideo.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    useTests.getState().setCard(FAKE_RENTAL_SERVER_ID)
    fakeR().setScenario('stopped')
    await flush()
    expect(useCreate.getState().gpu).toBe('both')
    expect(useEdit.getState().gpu).toBe('both')
    expect(useVideo.getState().gpu).toBe('both')
    expect(useTests.getState().card).toBeNull()
    expect(h.infos.filter((m) => m === RENTAL_GONE_MESSAGE)).toHaveLength(1)
  })
  it('goes back to the default card of the settings, when it is an own card', async () => {
    const own = useServers.getState().servers.find((s) => s.source !== 'rental')!
    useApp.setState({ settings: { ...useApp.getState().settings!, defaultGpu: own.id } })
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    fakeR().setScenario('none')
    await flush()
    expect(useCreate.getState().gpu).toBe(own.id)
  })
  it('a batch is never sent to the own cards in place of a rental that went away between two events', async () => {
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    // the state changed but the event has not come yet
    fakeR().state.rental = { ...fakeR().state.rental!, phase: 'stopped', connected: false }
    rental().apply(JSON.parse(JSON.stringify({ keys: rental().state!.keys, ssh: rental().state!.ssh, credit: null, rental: fakeR().state.rental, notice: null })))
    const before = h.fake.fake.state.submitted.length
    expect(await useCreate.getState().generate()).toBe(false)
    expect(h.fake.fake.state.submitted.length).toBe(before)
    expect(useCreate.getState().gpu).toBe('both')
    expect(h.infos).toContain(RENTAL_GONE_MESSAGE)
  })
  it('the test page keeps a listed rental and drops a gone one', () => {
    const { servers, statuses } = useServers.getState()
    expect(effectiveCard(FAKE_RENTAL_SERVER_ID, servers, statuses, rental().state!.rental)).toBe(FAKE_RENTAL_SERVER_ID)
    expect(effectiveCard(FAKE_RENTAL_SERVER_ID, servers, statuses, null)).not.toBe(FAKE_RENTAL_SERVER_ID)
  })
  it('the settings default card and the workflows leave the rental out', () => {
    const { servers, statuses } = useServers.getState()
    expect(gpuOptions(servers, statuses, false).map((o) => o.value)).not.toContain(FAKE_RENTAL_SERVER_ID)
    expect(gpuOptions(servers, statuses).map((o) => o.value)).toContain(FAKE_RENTAL_SERVER_ID)
    const lacking = missingNodeLines({ servers: [{ id: FAKE_RENTAL_SERVER_ID, ok: false, missingNodes: ['FancyNode'] }] } as never, servers, statuses)
    expect(lacking).toEqual([])
  })
  it('effectiveGpu never turns a rental into an own card by itself', () => {
    expect(effectiveGpu(FAKE_RENTAL_SERVER_ID, ['a'], [])).toBe('both')
    expect(effectiveGpu(FAKE_RENTAL_SERVER_ID, ['a'], [FAKE_RENTAL_SERVER_ID])).toBe(FAKE_RENTAL_SERVER_ID)
    expect(rentalAlive(rental().state!.rental, FAKE_RENTAL_SERVER_ID)).toBe(true)
  })
})

describe('boot', () => {
  it('a rental id that is gone at start is dropped without a message', async () => {
    h = await boot({ rental: 'none' })
    // a gone rental id was in the saved settings; boot reconciles it quietly
    expect(h.infos).not.toContain(RENTAL_GONE_MESSAGE)
    expect(useCreate.getState().gpu).toBe('both')
  })
  it('a listed rental at start is kept', async () => {
    h = await bootWithEvents({ rental: 'ready' })
    useCreate.getState().setGpu(FAKE_RENTAL_SERVER_ID)
    expect(useCreate.getState().gpu).toBe(FAKE_RENTAL_SERVER_ID)
  })
})
