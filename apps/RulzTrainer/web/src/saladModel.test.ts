// @vitest-environment happy-dom
// SaladCloud's part of the pages as plain functions: the order form (which GPU, at what price, for how long the limit pays), why a
// send cannot go yet, what a press came to, and the words for a machine.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LOCAL_REASON } from './gpusModel'
import { big, gpu, saladMachine, saladPreview, saladSend, small } from './saladFixtures'
import {
  firstForm, firstChoice, gpuRows, goOnText, limitsOf, machineLook, machineMenu, machineMoney, machineMoves, orderOf, orderPrice, orderProblem, paysFor, postSaladSend, readCountries, saladBlocked, saladResult, sendBodyOf, stopText, tooSmall, truths, whenEnds, type OrderForm
} from './saladModel'
import { pressKeys } from './useGpus'

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })
const STATES = { states: true, every: '250 steps' }
const NONE = { states: false, every: null }
const form = (o: Partial<OrderForm> = {}): OrderForm => ({ ...firstForm(saladPreview()), gpus: ['g3090'], dollars: '5', ...o })
beforeEach(() => { pressKeys['held'].clear() })
afterEach(() => { vi.unstubAllGlobals() })

describe('the order form', () => {
  it('begins with the server\'s values, no GPU and no limit: both are the person\'s to choose', () => {
    expect(firstForm(saladPreview())).toEqual({ gpus: [], priority: 'high', countries: '', cpu: '4', ram: '24', disk: '60', dollars: '', hours: '8', go: true, moves: '5' })
  })
  it('lists the GPUs that fit first, then by price at the chosen priority; one without a price there cannot be chosen', () => {
    const list = [small(), big(), gpu(), gpu({ id: 'x', name: 'New card', fit: { level: 'unknown', text: '?' }, prices: { high: 0.01 } })]
    expect(gpuRows(list, 'high').map((r) => r.gpu.id)).toEqual(['g3090', 'g4090', 'x', 'g3060'])
    const batch = gpuRows(list, 'batch')
    expect(batch[0]).toMatchObject({ price: 0.1, why: '' })
    expect(batch.find((r) => r.gpu.id === 'g4090')).toMatchObject({ price: null, why: 'SaladCloud has no price for it at this priority.' })
  })
  it('the price of an order is the highest of its GPUs, and none while one has no price', () => {
    const list = [gpu(), big()]
    expect(orderPrice(form(), list)).toBe(0.25)
    expect(orderPrice(form({ gpus: ['g3090', 'g4090'] }), list)).toBe(0.4)
    expect(orderPrice(form({ gpus: ['g3090', 'g4090'], priority: 'batch' }), list)).toBeNull()
    expect(orderPrice(form({ gpus: [] }), list)).toBeNull()
    expect(orderPrice(form({ gpus: ['gone'] }), list)).toBeNull()
  })
  it('says for how long the limit pays', () => {
    expect(paysFor('5', 0.25)).toBe('Pays for about 20.0 h at $0.250/h.')
    expect(paysFor('0,5', 0.25)).toBe('Pays for about 2.0 h at $0.250/h.')
    expect(paysFor('', 0.25)).toBe('')
    expect(paysFor('5', null)).toBe('')
  })
  it('keeps CPU, RAM and disk within what every chosen GPU allows', () => {
    expect(limitsOf(['g3090', 'g4090'], [gpu(), big()])).toEqual({ cpu: [2, 8], ram_gb: [8, 30], disk_gb: [20, 200] })
    expect(limitsOf([], [gpu()])).toBeNull()
  })
  it('reads countries as two letters each', () => {
    expect(readCountries(' US, de;fr  us')).toEqual(['us', 'de', 'fr'])
    expect(readCountries('')).toEqual([])
    expect(readCountries('Germany')).toBeNull()
  })
  it('names the first thing that is missing or wrong', () => {
    const list = [gpu(), big(), small()]
    const says = (o: Partial<OrderForm>) => orderProblem(form(o), list)
    expect(says({})).toBe('')
    expect(says({ gpus: [] })).toBe('Choose a GPU.')
    expect(says({ gpus: ['gone'] })).toBe('SaladCloud does not list a chosen GPU any more. Choose again.')
    expect(says({ gpus: ['g4090'], priority: 'batch' })).toBe('RTX 4090 (24 GB) has no price at this priority. Choose another priority or GPU.')
    expect(says({ countries: 'Germany' })).toMatch(/two letters/)
    expect(says({ cpu: '20' })).toBe('CPUs: a whole number from 1 to 16.')
    expect(says({ ram: '4.5' })).toBe('RAM: a whole number from 4 to 60 GB.')
    expect(says({ gpus: ['g4090'], ram: '40' })).toBe('RAM: a whole number from 8 to 30 GB.')
    expect(says({ disk: '' })).toBe('Disk: a whole number from 20 to 250 GB.')
    expect(says({ dollars: '' })).toBe('Type a spending limit in dollars.')
    expect(says({ dollars: '0.02' })).toBe('The spending limit must pay for at least 15 minutes: $0.07 or more.')
    expect(says({ dollars: '1001' })).toBe('The spending limit can be $1000 at most.')
    expect(says({ hours: '100' })).toBe('The time without this PC must be from 0.5 to 72 hours.')
    for (const moves of ['', '0', '21', '1.5']) expect(says({ moves })).toBe('Other machines at most: a whole number from 1 to 20.')
    expect(says({ moves: '', go: false })).toBe('')
  })
  it('sends numbers, and the price that was shown', () => {
    expect(orderOf(form({ countries: 'us', dollars: '2,5' }), [gpu()])).toEqual({ gpus: ['g3090'], priority: 'high', countries: ['us'], cpu: 4, ram_gb: 24, disk_gb: 60, price: 0.25, dollars: 2.5, window_hours: 8, moves: 5 })
  })
  it('sends no moves when the run is to end with its machine', () => {
    expect(orderOf(form({ go: false }), [gpu()]).moves).toBe(0)
    expect(firstForm(saladPreview({ order: { ...saladPreview().order, moves: 0 } }))).toMatchObject({ go: false, moves: '1' })
  })
  it('says what a machine that is taken away costs, and what happens then', () => {
    expect(goOnText(STATES)).toMatch(/^The run can then continue from its last training state on this PC \(it saves one every 250 steps\)\. If none is here yet, it begins from the start\. .*paid time, within the same spending limit/)
    expect(goOnText({ states: true, every: null })).toContain('from its last training state on this PC. If none')
    expect(goOnText(NONE)).toMatch(/begins from the start on another machine, once at most/)
    for (const on of [STATES, NONE]) expect(goOnText(on)).toContain('Nothing is billed while no machine runs. When none comes within 6 hours, the run ends.')
    expect(truths(form(), STATES)[1]).toBe('It can be taken away at any time. The run can then continue on another machine, from its last training state on this PC. If none is here yet, it begins from the start.')
    expect(truths(form(), NONE)[1]).toBe('It can be taken away at any time. The run can then begin from the start on another machine, once at most.')
    expect(truths(form({ go: false }), STATES)[1]).toBe('It can be taken away at any time. The run is over then, and what is not on this PC yet is lost.')
  })
  it('states what is different from a machine of your own, with the time that was chosen', () => {
    const text = truths(form({ hours: '6' }), STATES).join(' ')
    expect(text).toMatch(/belongs to someone else/)
    expect(text).toMatch(/taken away/)
    expect(text).toMatch(/disk is not kept/)
    expect(text).toMatch(/6 hours/)
    expect(truths(form({ hours: '' }), STATES).join(' ')).not.toMatch(/NaN|undefined|after\s+hours/)
  })
})

describe('sending', () => {
  it('is held back by the plan first, then the files, then the order', () => {
    const file = { key: 'f0', name: 'm.safetensors', path: 'C:/m', keys: null, bytes: 5, kind: 'file' as const, standard: null, source: null, options: [{ key: 'upload', label: 'Upload' }], default: null }
    const p = saladPreview({ files: [file] })
    const c = firstChoice(p)
    expect(saladBlocked(p, c, form(), false)).toBe(LOCAL_REASON)
    expect(saladBlocked(saladPreview({ blockers: [{ key: 'dataset_dir', path: '', reason: 'empty path' }] }), c, form(), true)).toMatch(/No dataset is picked/)
    expect(saladBlocked(p, c, form({ gpus: [] }), true)).toBe('Choose a GPU.')
    expect(saladBlocked(p, c, form(), true)).toBe('Choose how m.safetensors gets to the machine.')
    c.choices.f0 = 'upload'
    expect(saladBlocked(p, c, form(), true)).toMatch(/Confirm the uploads/)
    c.confirmUploads = true
    expect(saladBlocked(p, c, form(), true)).toBe('')
    expect(saladBlocked(saladPreview({ gpus: [], gpus_message: 'SaladCloud did not answer.' }), c, form(), true)).toBe('SaladCloud did not answer.')
  })
  it('reads a limit with the dollar sign, and says what a limit must be', () => {
    const p = saladPreview()
    expect(orderProblem(form({ dollars: ' $5 ' }), p.gpus)).toBe('')
    expect(orderOf(form({ dollars: '$5' }), p.gpus).dollars).toBe(5)
    expect(paysFor('$5', 0.25)).toBe('Pays for about 20.0 h at $0.250/h.')
    expect(orderProblem(form({ dollars: 'five' }), p.gpus)).toBe('Type a spending limit in dollars, as a number such as 5.')
  })
  it('says again before the send that a chosen GPU is too small', () => {
    const p = saladPreview()
    const small = p.gpus.map((g) => ({ ...g, fit: { level: 'no' as const, text: 'Needs 20 GB.' } }))
    expect(tooSmall(form(), p.gpus)).toBe('')
    expect(tooSmall(form(), small)).toBe(`${small.find((g) => g.id === form().gpus[0])!.name} is too small for this run. It would probably stop with a memory error, and that time is paid too.`)
    expect(tooSmall(form({ gpus: [] }), small)).toBe('')
  })
  it('one hour is one hour', () => {
    expect(truths(form({ hours: '1' }), STATES).join(' ')).toContain('after about 1 hour,')
    expect(truths(form(), STATES).join(' ')).toContain('after about 8 hours,')
  })
  it('sends the plan it showed, the order and what was confirmed', () => {
    const p = saladPreview()
    const c = { ...firstChoice(p), confirmUploads: true }
    expect(sendBodyOf(p, c, form(), 'k12345678')).toEqual({
      confirm: true, start_key: 'k12345678', preview: 'pv1', uploads_hash: 'h1', confirm_uploads: true, choices: {}, order: orderOf(form(), p.gpus)
    })
  })
  it('the same press after no answer keeps its start key; another limit is another press', async () => {
    const keys: string[] = []
    vi.stubGlobal('fetch', vi.fn(async (_u: string, init: RequestInit) => { keys.push(JSON.parse(String(init.body)).start_key); throw new TypeError('network') }))
    const p = saladPreview()
    const c = { ...firstChoice(p), confirmUploads: true }
    expect(saladResult(await postSaladSend(p, c, form())).kind).toBe('no_answer')
    await postSaladSend(p, c, form())
    await postSaladSend(p, c, form({ dollars: '6' }))
    expect(keys[1]).toBe(keys[0])
    expect(keys[2]).not.toBe(keys[0])
  })
  it('an uncertain, an unknown and a changed answer each say what to do next', async () => {
    const p = saladPreview()
    const c = { ...firstChoice(p), confirmUploads: true }
    const answer = async (status: number, body: unknown) => {
      vi.stubGlobal('fetch', vi.fn(async () => json(status, body)))
      return saladResult(await postSaladSend(p, c, form()))
    }
    expect(await answer(200, { state: 'sent', send: saladSend(), message: 'On its way.' })).toMatchObject({ kind: 'sent', text: 'On its way.' })
    const unsure = await answer(202, { state: 'uncertain', send: saladSend(), message: 'The disk is full.' })
    expect(unsure).toMatchObject({ kind: 'uncertain' })
    expect(unsure.text).toMatch(/^The disk is full\. .*Look at it below/)
    expect(await answer(502, { state: 'unknown', error: 'unknown', message: 'x' })).toMatchObject({ kind: 'unknown' })
    const dearer = await answer(409, { state: 'refused', error: 'price', message: 'The price is $0.300 per hour now, not $0.250: nothing was ordered.', new_price: 0.3 })
    expect(dearer).toMatchObject({ kind: 'changed' })
    expect(await answer(409, { error: 'preview_gone', message: 'This preview is too old.' })).toMatchObject({ kind: 'changed' })
    expect(await answer(409, { state: 'refused', error: 'quota', message: 'All machines are taken.' })).toEqual({ kind: 'refused', text: 'All machines are taken.' })
    expect(await answer(502, { state: 'refused', error: 'network', message: 'Nothing was ordered: no answer.' })).toEqual({ kind: 'refused', text: 'Nothing was ordered: no answer.' })
    expect(await answer(403, { error: 'local_only', message: 'x' })).toEqual({ kind: 'local_only', text: LOCAL_REASON })
  })
})

describe('a machine', () => {
  it('has a word for each state', () => {
    const look = (o: Parameters<typeof saladMachine>[0]) => machineLook(saladMachine(o))
    expect(look({})).toEqual({ label: 'Running', tone: 'ok' })
    expect(look({ state: 'preparing', on: false })).toEqual({ label: 'Preparing (not billed)', tone: '' }) // (the accent is red: it would look like a fault)
    expect(look({ state: 'starting', on: false })).toEqual({ label: 'Starting (not billed)', tone: '' })
    expect(look({ state: 'loading', on: false })).toEqual({ label: 'Starting (not billed)', tone: '' }) // (a machine without a record here)
    expect(look({ state: 'stopping' })).toEqual({ label: 'Stopping', tone: 'warn' })
    expect(look({ state: 'moving', on: false, moves: 1 })).toEqual({ label: 'Looking for another machine (not billed)', tone: 'warn' })
    expect(look({ state: 'moving', on: true, moves: 1 })).toEqual({ label: 'Looking for another machine', tone: 'warn' }) // (the old one is still listed)
    expect(look({ state: 'stopped', open: false, on: false })).toEqual({ label: 'Ended', tone: '' })
    expect(look({ alert: 'It is still running.' })).toMatchObject({ tone: 'danger' })
    expect(look({ state: 'starting', on: false, alert: 'It cannot be seen.' })).toEqual({ label: 'Starting', tone: 'danger' }) // (nobody knows what is billed)
    expect(look({ state: 'gone', open: false, on: false, left_alone: true })).toEqual({ label: 'Not looked after', tone: 'warn' })
    expect(look({ state: 'stopped', open: false, on: true })).toEqual({ label: 'Runs again', tone: 'danger' }) // (somebody started it after its end)
    expect(look({ state: 'something new' })).toMatchObject({ label: 'something new' })
  })
  it('says what it costs: spent of the limit, and the hours that are left', () => {
    expect(machineMoney(saladMachine())).toBe('$0.250/h · $1.25 of $5.00 spent · about 15.0 h left')
    expect(machineMoney(saladMachine({ on: false, spent: 0, state: 'preparing' }))).toBe('$0.250/h · $0.00 of $5.00 spent')
    expect(machineMoney(saladMachine({ limit: null, spent: null }))).toBe('$0.250/h')
    expect(machineMoney(saladMachine({ running: 2 }))).toBe('$0.500/h for 2 machines · $1.25 of $5.00 spent · about 7.5 h left')
    expect(machineMoney(saladMachine({ want: 'gone', state: 'stopping' }))).toBe('$0.250/h · $1.25 of $5.00 spent')
  })
  it('offers a stop anywhere, another limit on this PC, and "leave alone" only when it cannot be seen', () => {
    const ids = (o: Parameters<typeof saladMachine>[0], local = true) => machineMenu(saladMachine(o), local)
    expect(ids({})).toEqual({ stop: true, limit: { disabled: false, reason: '' }, forget: null })
    expect(ids({ state: 'stopped', want: 'stop', open: false, on: true })).toEqual({ stop: true, limit: null, forget: null })
    expect(ids({ state: 'stopped', want: 'stop', open: false, on: false }).stop).toBe(false)
    expect(ids({}, false).limit).toEqual({ disabled: true, reason: LOCAL_REASON })
    expect(ids({ can_forget: true }).forget).toEqual({ disabled: false, reason: '' })
    expect(ids({ ours: false, limit: null })).toMatchObject({ stop: true, limit: null })
    expect(ids({ want: 'stop', state: 'stopping' })).toMatchObject({ stop: false, limit: null })
    expect(ids({ want: 'stop', state: 'stopping', alert: 'It is still running.' })).toMatchObject({ stop: true })
    expect(ids({ open: false, state: 'stopped', on: false })).toEqual({ stop: false, limit: null, forget: null })
  })
  it('says how often it was taken away, and what happens the next time', () => {
    const says = (o: Parameters<typeof saladMachine>[0]) => machineMoves(saladMachine(o))
    expect(says({})).toBe('')
    expect(says({ moves: 1 })).toBe('SaladCloud took the machine away once. The run can move to another machine at most 4 more times.')
    expect(says({ moves: 4 })).toBe('SaladCloud took the machine away 4 times. The run can move to another machine once more.')
    expect(says({ moves: 5 })).toBe('SaladCloud took the machine away 5 times. If that happens again, the run is over.')
    expect(says({ moves: 2, open: false })).toBe('SaladCloud took the machine away 2 times.')
    expect(says({ moves: 2, want: 'stop', state: 'stopping' })).toBe('SaladCloud took the machine away 2 times.')
  })
  it('a stop while there is no machine loses nothing that is here', () => {
    expect(stopText(saladMachine({ state: 'moving', on: false }), true)).toBe('The search for another machine ends, and the run does not go on. What is on this PC stays here.')
    expect(stopText(saladMachine({ state: 'moving', on: true }), true)).toBe('The search for another machine ends, and the run does not go on. The old machine is still listed as running: it ends too, and what is not on this PC yet is lost.')
    expect(stopText(saladMachine(), true)).toContain('To keep the files of my-lora, use Stop the run instead.')
    expect(stopText(saladMachine(), false)).toBe('It ends at once, and its disk is deleted. What is not on this PC yet is lost.')
  })
  it('says when SaladCloud ends it without this PC', () => {
    const now = new Date(2026, 11, 31, 10, 0).getTime()
    expect(whenEnds(saladMachine({ ends_at: now / 1000 + 3 * 3600 }), now)).toMatch(/^If this PC goes off, SaladCloud ends it at .*13:00|1:00/)
    expect(whenEnds(saladMachine({ ends_at: null }), now)).toBe('')
    expect(whenEnds(saladMachine({ ends_at: now / 1000 + 3600, want: 'gone', state: 'stopping' }), now)).toBe('')
    expect(whenEnds(saladMachine({ ends_at: now / 1000 - 60 }), now)).toBe('')
  })
})
