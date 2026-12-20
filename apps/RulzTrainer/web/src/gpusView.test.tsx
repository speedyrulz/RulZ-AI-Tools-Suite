// The cards and offer rows drawn (server-side render, no browser): what a remote device sees greyed and why, "fit unknown"
// said as it is, the run link only when its id is known, and the destroy dialog's first look.
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { InstanceCard, sendFor } from './GpusInstances'
import { OfferRow } from './GpusRent'
import { DestroyDialog, RemoveFleetDialog } from './GpusDialogs'
import { LOCAL_REASON, sendLine } from './gpusModel'
import type { FleetTopic, Offer, VastInstance } from './gpusModel'
import type { Send, SendStep } from './sendModel'

const inst = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 4242, label: 'rig', status: 'running', gpu_name: 'RTX 5090', num_gpus: 1, dph_total: 0.45, per_hour: 0.45, billing: true, ours: true, machine_id: 777, up: true, stopped: false,
  on_account: true, in_fleet: true, mark: 'favorite', stopping: false, send: null, update_job: null,
  fleet: { state: 'running', accept: true, error: null, age: 5, run: { job: 'krea-1', stage: 'training', step: 600, total: 2000, running: true, eta: 3600 }, trainer: { version: '4.100.0', commit: 'abc' }, newer: { version: '4.101.0', behind: 2 }, updating: false, update: null, disk_free_gb: 120, disk_total_gb: 300 },
  actions: { stop: true, start: false, destroy: true, reboot: true, update: true, remove_from_fleet: true, favorite: true, ignore: true }, local_only: ['start', 'destroy'], ...over
})
const topic: FleetTopic = { available: true, runs: { 'fleet:k1': { state: 'running', step: 700, total: 2000, loss: 0.1, eta: 3000, stage: 'training', instance: 4242, label: 'rig' } } }
const offer = (over: Partial<Offer> = {}): Offer => ({
  id: 5, machine_id: 50, host_id: 1, gpu_name: 'RTX 4090', num_gpus: 1, gpu_ram_gb: 24, gpu_total_ram_gb: 24, dph_total: 0.4, storage_dph: 0.01, min_bid: null, dlperf: 1, tflops: 1, reliability: 0.99,
  inet_up: 1, inet_down: 800, cpu_cores: 16, cpu_ram_gb: 64, disk_bw: 1, geolocation: 'US', country: 'US', verified: true, datacenter: false, static_ip: false, type: 'ask', rentable: true,
  favorite: true, disk_gb: 200, can_rent: true, why_not: '', fit: { level: 'unknown', text: 'Not estimated for a race.' }, recommended: false, within_margin: true, ...over
})

describe('a card of an instance that left the account', () => {
  const gone = () => inst({ on_account: false, left_account: true, up: false, status: 'not on the account', mark: '', fleet: { ...inst().fleet!, state: 'gone', run: null, newer: null }, actions: { ...inst().actions, stop: false, destroy: false } })

  it('says why it is listed and has a button to take it off the list', () => {
    const html = renderToStaticMarkup(createElement(InstanceCard, { inst: gone(), topic: null, local: true, render: null, onPick: () => undefined }))
    expect(html).toContain('Not on the account')
    expect(html).toContain('It is not on your vast.ai account any more')
    expect(html).toContain('data-testid="inst-left-4242"')
    expect(html).toMatch(/<button[^>]*>.*?Remove from this list<\/button>/)
  })

  it('an instance on the account has no such line or button', () => {
    const html = renderToStaticMarkup(createElement(InstanceCard, { inst: inst(), topic: null, local: true, render: null, onPick: () => undefined }))
    expect(html).not.toContain('inst-left-')
    expect(html).not.toContain('Remove from this list')
  })

  it('a card missing from an account list that cannot be believed has no such line, and the usual question', () => {
    const unsure = { ...gone(), left_account: false }
    const html = renderToStaticMarkup(createElement(InstanceCard, { inst: unsure, topic: null, local: true, render: null, onPick: () => undefined }))
    expect(html).toContain('Not on the account')
    expect(html).not.toContain('inst-left-')
    expect(html).not.toContain('any more')
    const ask = renderToStaticMarkup(createElement(RemoveFleetDialog, { inst: unsure, onClose: () => undefined, onDone: () => undefined }))
    expect(ask).toContain('from the Fleet?')
    expect(ask).not.toContain('nothing changes there')
    expect(ask).toContain('A run still going on it goes on there, but is listed as stopped here')
  })

  it('the question says nothing changes on vast.ai and what happens to its runs', () => {
    const ask = (i: VastInstance) => renderToStaticMarkup(createElement(RemoveFleetDialog, { inst: i, onClose: () => undefined, onDone: () => undefined }))
    const old = ask(gone())
    expect(old).toContain('from this list?')
    expect(old).toContain('It is not on your vast.ai account any more, so nothing changes there')
    expect(old).toContain('Its runs stay on the Runs page')
    const live = ask(inst())
    expect(live).toContain('from the Fleet?')
    expect(live).toContain('A run still going on it goes on there, but is listed as stopped here')
  })
})

describe('instance card', () => {
  it('shows GPU, state, price, version, mark and a run link to the run id from the live topic', () => {
    const html = renderToStaticMarkup(createElement(InstanceCard, { inst: inst(), topic, local: true, render: null, onPick: () => undefined }))
    expect(html).toContain('RTX 5090')
    expect(html).toContain('Training')
    expect(html).toContain('$0.450/h')
    expect(html).toContain('4.100.0')
    expect(html).toContain('Newer: 4.101.0')
    expect(html).toContain('Favorite machine')
    expect(html).toContain('href="/app/runs/fleet%3Ak1"')
    expect(html).toContain('step 700 of 2000')
  })

  it('links to the Runs list while the run id is not known yet', () => {
    const html = renderToStaticMarkup(createElement(InstanceCard, { inst: inst(), topic: null, local: true, render: null, onPick: () => undefined }))
    expect(html).toContain('href="/app/runs"')
    expect(html).not.toContain('fleet%3A')
  })
})

describe('offer row', () => {
  it('says fit unknown, the 15% rule, and greys Rent with the reason on a remote device', () => {
    const html = renderToStaticMarkup(createElement(OfferRow, { o: offer(), margin: 0.15, local: false, intentsOpen: false, onRent: () => undefined }))
    expect(html).toContain('Fit unknown')
    expect(html).toContain('Favorite, within 15% of the cheapest')
    expect(html).toContain('disabled=""')
    expect(html).toContain(LOCAL_REASON)
  })

  it('leaves Rent live on the PC', () => {
    const html = renderToStaticMarkup(createElement(OfferRow, { o: offer({ fit: { level: 'ok', text: 'Fits' } }), margin: 0.15, local: true, intentsOpen: false, onRent: () => undefined }))
    expect(html).not.toContain('disabled=""')
    expect(html).toContain('>Fits<')
  })

  it('greys Rent with the lock reason while a rent is sending or unsettled', () => {
    const html = renderToStaticMarkup(createElement(OfferRow, { o: offer(), margin: 0.15, local: true, intentsOpen: false, lock: 'A rent is being sent. Wait for its answer.', onRent: () => undefined }))
    expect(html).toContain('disabled=""')
    expect(html).toContain('A rent is being sent')
  })

  it('names the open rent as the reason', () => {
    const html = renderToStaticMarkup(createElement(OfferRow, { o: offer(), margin: 0.15, local: true, intentsOpen: true, onRent: () => undefined }))
    expect(html).toContain('Another rent is still open')
  })
})

describe('destroy dialog', () => {
  it('starts on its check and offers the destroy button greyed with the instance named', () => {
    const html = renderToStaticMarkup(createElement(DestroyDialog, { inst: inst(), onClose: () => undefined, onDone: () => undefined }))
    expect(html).toContain('Destroy instance 4242')
    expect(html).toContain('cannot be undone')
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>[^<]*<svg[^>]*>.*?<\/svg>Destroy for good/s)
  })
})

// ---------------------------------------------------------------- a send on its way (4.138.0)

const step = (key: string, label: string, state: SendStep['state'], over: Partial<SendStep> = {}): SendStep => ({ key, label, state, text: null, frac: null, started: null, ended: null, ...over })
const send = (over: Partial<Send> = {}): Send => ({
  id: 's1', job: 'my-new-lora', created: 1, instance: 4242, label: 'rig', after: 'leave', idle_minutes: null, state: 'going', step: 'datasets',
  steps: [step('check', 'Check the settings', 'done'), step('rent', 'Rent the instance', 'skipped'), step('wait', 'Wait for the instance', 'done'),
    step('datasets', 'Upload the datasets', 'going', { text: '212 of 540 MB', frac: 0.39 }), step('start', 'Start the run', 'waiting')],
  error: null, warnings: [], per_hour: 0.45, rented: false, started: null, run_id: null, entry: null, countdown: null, action: null, result: null, origin: 'this_pc',
  actions: { cancel: true, retry: false, keep: false, dismiss: false, after: false, destroy: false }, ...over
})
const idle = (over: Partial<VastInstance> = {}): VastInstance => {
  const i = inst()
  return { ...i, fleet: i.fleet ? { ...i.fleet, state: 'idle', run: null } : i.fleet, ...over }
}

describe('the step of a send', () => {
  it('names the step that is going, counted without the skipped ones, with its own text and share', () => {
    expect(sendLine({ id: 's1', job: 'my-new-lora', state: 'going' }, send())).toEqual({ job: 'my-new-lora', headline: 'Step 3 of 4: Upload the datasets', text: '212 of 540 MB', frac: 0.39, tone: 'going' })
  })

  it('falls back to the step the send names, and to the key of a step without a label', () => {
    const s = send({ step: 'wait', steps: [step('check', 'Check the settings', 'done'), step('wait', '', 'waiting'), step('start', 'Start the run', 'waiting')] })
    expect(sendLine(null, s)?.headline).toBe('Step 2 of 3: wait')
  })

  it('still names the job and the state while the sends list has not answered', () => {
    expect(sendLine({ id: 's1', job: 'my-new-lora', state: 'going' }, null)).toEqual({ job: 'my-new-lora', headline: 'Sending', text: '', frac: null, tone: 'going' })
    expect(sendLine({ id: 's1', job: 'my-new-lora', state: 'waiting' }, null)).toEqual({ job: 'my-new-lora', headline: 'Waiting for its turn', text: '', frac: null, tone: 'waiting' })
  })

  it('says that a send failed or was interrupted, with the reason', () => {
    expect(sendLine(null, send({ state: 'failed', error: 'The instance refused the run.' }))).toEqual({ job: 'my-new-lora', headline: 'The send failed', text: 'The instance refused the run.', frac: null, tone: 'failed' })
    expect(sendLine(null, send({ state: 'interrupted' }))?.headline).toBe('The send was interrupted')
  })

  it('is nothing once the send is over or the run is going (the run line says how far that is)', () => {
    for (const state of ['done', 'cancelled', 'running'] as const) expect(sendLine({ id: 's1', job: 'a', state }, send({ state }))).toBeNull()
    expect(sendLine(null, null)).toBeNull()
    expect(sendLine(undefined, undefined)).toBeNull()
  })

  it('keeps a share inside 0 to 1', () => {
    const at = (frac: number) => sendLine(null, send({ steps: [step('datasets', 'Upload the datasets', 'going', { frac })] }))?.frac
    expect([at(-0.2), at(1.7)]).toEqual([0, 1])
  })
})

describe('the send of an instance', () => {
  it('is the one the instance names, else the one the sends list says is for it', () => {
    const other = send({ id: 's2', instance: 77 })
    const mine = send({ id: 's1', instance: null })
    expect(sendFor(idle({ send: { id: 's1', job: 'my-new-lora', state: 'going' } }), [other, mine])).toBe(mine)
    expect(sendFor(idle(), [other, send({ id: 's3', instance: 4242 })])?.id).toBe('s3')
    expect(sendFor(idle(), [other])).toBeNull()
    expect(sendFor(idle(), undefined)).toBeNull()
  })
})

describe('instance card while a run is sent to it', () => {
  const card = (i: VastInstance, s: Send | null) => renderToStaticMarkup(createElement(InstanceCard, { inst: i, topic: null, local: true, render: null, send: s, onPick: () => undefined }))

  it('says which run is coming and which step the send is on, in place of "No run going."', () => {
    const html = card(idle({ send: { id: 's1', job: 'my-new-lora', state: 'going' } }), send())
    expect(html).toContain('data-testid="inst-send-4242"')
    expect(html).toContain('Sending my-new-lora here')
    expect(html).toContain('Step 3 of 4: Upload the datasets')
    expect(html).toContain('212 of 540 MB')
    expect(html).toContain('aria-valuenow="39"')
    expect(html).toContain('width:39%')
    expect(html).toContain('The run starts by itself when the send is through.')
    expect(html).not.toContain('No run going.')
  })

  it('says so with only the instance\'s own note of the send (the sends list not read yet)', () => {
    const html = card(idle({ send: { id: 's1', job: 'my-new-lora', state: 'going' } }), null)
    expect(html).toContain('Sending my-new-lora here')
    expect(html).toContain('rz-progress__fill--busy')
    expect(html).not.toContain('No run going.')
  })

  it('shows a failed send with its reason and no bar', () => {
    const html = card(idle(), send({ state: 'failed', error: 'The instance refused the run.' }))
    expect(html).toContain('gp-send--failed')
    expect(html).toContain('The send failed')
    expect(html).toContain('The instance refused the run.')
    expect(html).not.toContain('role="progressbar"')
  })

  it('says "No run going." when nothing is sent and nothing runs', () => {
    const html = card(idle(), null)
    expect(html).toContain('No run going.')
    expect(html).not.toContain('inst-send-')
  })
})
