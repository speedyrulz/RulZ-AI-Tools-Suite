// The cards and offer rows drawn (server-side render, no browser): what a remote device sees greyed and why, "fit unknown"
// said as it is, the run link only when its id is known, and the destroy dialog's first look.
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { InstanceCard } from './GpusInstances'
import { OfferRow } from './GpusRent'
import { DestroyDialog } from './GpusDialogs'
import { LOCAL_REASON } from './gpusModel'
import type { FleetTopic, Offer, VastInstance } from './gpusModel'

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
