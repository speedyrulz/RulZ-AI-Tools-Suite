import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  canDestroy, changedCount, DESTROY_START, destroyBody, destroyReducer, destroyWhyNot, errorText, eventText, fitBadge, groupFilters, instanceMenu, isLocalOnlyError, leftover, removeLabel,
  isRunGoing, LOCAL_REASON, localGate, marginMark, mergeEvents, needsText, newStartKey, orderOffers, overlayFleet, PressKeys, pressNote, pressOutcome, rebootAsk,
  applyOverrides, chainedPoll, releasedRemoved, removedExpired, REMOVED_HOLD_MS, REMOVED_MAX, placeholderInstance, settledPending, STARTING_GIVE_UP_MS, rentGate, rentLockAfter, isRentOpen, RENT_SENDING, RENT_UNSETTLED, runIdFor, runLine, spendNotes, START_KEY_RE, stateLook, updateLines, updateNeedsDiscard, watchText, downloadRows
} from './gpusModel'
import type { DestroyCheck, DestroyState, FilterDef, FleetTopic, Offer, SpendAnswer, VastInstance } from './gpusModel'

const inst = (over: Partial<VastInstance> = {}): VastInstance => ({
  id: 4242, label: 'rig', status: 'running', gpu_name: 'RTX 5090', num_gpus: 1, dph_total: 0.45, per_hour: 0.45, billing: true, ours: true, machine_id: 777, up: true, stopped: false,
  on_account: true, in_fleet: true, mark: '', stopping: false, send: null, update_job: null,
  fleet: { state: 'idle', accept: true, error: null, age: 5, run: null, trainer: { version: '4.100.0', commit: 'abc' }, newer: null, updating: false, update: null, disk_free_gb: 120, disk_total_gb: 300 },
  actions: { stop: true, start: false, destroy: true, reboot: true, update: true, remove_from_fleet: true, favorite: true, ignore: true },
  local_only: ['start', 'destroy'], ...over
})

const offer = (id: number, over: Partial<Offer> = {}): Offer => ({
  id, machine_id: id * 10, host_id: 1, gpu_name: 'RTX 4090', num_gpus: 1, gpu_ram_gb: 24, gpu_total_ram_gb: 24, dph_total: 0.4, storage_dph: 0.01, min_bid: null, dlperf: 1, tflops: 1,
  reliability: 0.99, inet_up: 1, inet_down: 800, cpu_cores: 16, cpu_ram_gb: 64, disk_bw: 1, geolocation: 'US', country: 'US', verified: true, datacenter: false, static_ip: false,
  type: 'ask', rentable: true, favorite: false, disk_gb: 200, can_rent: true, why_not: '', fit: { level: 'ok', text: 'Fits 24 GB' }, recommended: false, within_margin: null, ...over
})

describe('local-only', () => {
  it('greys with the one reason on a remote browser and is open on the PC', () => {
    expect(localGate(false)).toEqual({ disabled: true, reason: LOCAL_REASON })
    expect(localGate(true).disabled).toBe(false)
    expect(LOCAL_REASON).toBe('Only from a browser on this PC.')
  })

  it('knows the 403 local_only answer and says the same sentence', () => {
    const e = { status: 403, code: 'local_only', message: 'The server text' }
    expect(isLocalOnlyError(e)).toBe(true)
    expect(isLocalOnlyError({ status: 403, code: 'token' })).toBe(false)
    expect(errorText(e)).toBe(LOCAL_REASON)
    expect(errorText({ status: 409, code: 'x', message: 'Plain' })).toBe('Plain')
    expect(errorText(null, 'fallback')).toBe('fallback')
  })

  it('draws start and destroy greyed with the reason on a remote device, still draws stop, reboot and update', () => {
    const stopped = inst({ stopped: true, up: false, actions: { ...inst().actions, start: false, destroy: false, stop: false } })
    // the instances route already says start/destroy false for a remote browser; the menu still names the reason
    const remote = instanceMenu(stopped, false, null)
    const start = remote.find((m) => m.id === 'start')!
    const destroy = remote.find((m) => m.id === 'destroy')!
    expect(start.disabled).toBe(true)
    expect(start.note).toBe(LOCAL_REASON)
    expect(destroy.disabled).toBe(true)
    expect(destroy.note).toBe(LOCAL_REASON)
    const running = instanceMenu(inst(), false, null)
    expect(running.find((m) => m.id === 'stop')!.disabled).toBe(false)
    expect(running.find((m) => m.id === 'reboot')!.disabled).toBe(false)
    expect(running.find((m) => m.id === 'destroy')!.note).toBe(LOCAL_REASON) // even when the server flag says yes
  })

  it('opens start and destroy on the PC when the server allows them', () => {
    const m = instanceMenu(inst({ stopped: true, up: false, actions: { ...inst().actions, start: true, stop: false } }), true, null)
    expect(m.find((x) => x.id === 'start')!.disabled).toBe(false)
    expect(m.find((x) => x.id === 'destroy')!.disabled).toBe(false)
    expect(m.find((x) => x.id === 'destroy')!.danger).toBe(true)
  })

  it('says why a stopped-only or Fleet-only action is off instead of leaving it out', () => {
    const m = instanceMenu(inst({ in_fleet: false, fleet: null, actions: { ...inst().actions, reboot: false, update: false, remove_from_fleet: false } }), true, null)
    expect(m.find((x) => x.id === 'reboot')).toMatchObject({ disabled: true, note: 'It is not in the Fleet.' })
    expect(m.find((x) => x.id === 'start')).toMatchObject({ disabled: true, note: 'Only a stopped instance can start.' })
    expect(m.map((x) => x.id)).toEqual(['stop', 'start', 'reboot', 'update', 'render', 'favorite', 'ignore', 'fleet_remove', 'destroy'])
  })

  it('calls taking a card the account no longer has off the Fleet "Remove from this list"', () => {
    const gone = inst({ on_account: false, left_account: true, up: false, status: 'not on the account', actions: { ...inst().actions, stop: false, destroy: false } })
    expect(leftover(gone)).toBe(true)
    expect(removeLabel(gone)).toBe('Remove from this list')
    expect(instanceMenu(gone, true, null).find((x) => x.id === 'fleet_remove')).toMatchObject({ label: 'Remove from this list', disabled: false })
    // on the account, not in the Fleet, or the server does not allow it: the usual name, and no leftover card
    expect(leftover(inst())).toBe(false)
    expect(instanceMenu(inst(), true, null).find((x) => x.id === 'fleet_remove')).toMatchObject({ label: 'Remove from the Fleet', disabled: false })
    expect(leftover(inst({ on_account: false, in_fleet: false, fleet: null }))).toBe(false)
    expect(leftover(inst({ on_account: false, actions: { ...inst().actions, remove_from_fleet: false } }))).toBe(false)
    expect(leftover(inst({ on_account: false, left_account: true, placeholder: true }))).toBe(false)
    expect(leftover(inst({ on_account: false, left_account: true, in_fleet: false, fleet: null }))).toBe(false)
    expect(leftover(inst({ on_account: false, left_account: true, actions: { ...inst().actions, remove_from_fleet: false } }))).toBe(false)
  })

  it('keeps the usual name while the account list cannot be believed (no key, no read yet, a failed read, a new rental)', () => {
    // missing from the list, but the server does not say it has left: it may be alive, so no "nothing changes there"
    for (const left of [false, undefined]) {
      const unsure = inst({ on_account: false, left_account: left, up: false, status: 'not on the account', actions: { ...inst().actions, stop: false, destroy: false } })
      expect(leftover(unsure)).toBe(false)
      expect(removeLabel(unsure)).toBe('Remove from the Fleet')
      expect(instanceMenu(unsure, true, null).find((x) => x.id === 'fleet_remove')).toMatchObject({ label: 'Remove from the Fleet', disabled: false })
    }
  })

  it('greys the update entry while an update goes', () => {
    const m = instanceMenu(inst({ update_job: { state: 'going', message: 'x', started: 1, ended: null } }), true, null)
    expect(m.find((x) => x.id === 'update')).toMatchObject({ disabled: true, label: 'Updating the Trainer' })
  })

  it('names the favorite and ignore toggles by the mark', () => {
    const m = instanceMenu(inst({ mark: 'favorite' }), true, null)
    expect(m.find((x) => x.id === 'favorite')!.label).toBe('Remove from favorite machines')
    expect(instanceMenu(inst({ mark: 'ignored' }), true, null).find((x) => x.id === 'ignore')!.label).toBe('Stop ignoring this machine')
    expect(instanceMenu(inst({ machine_id: null, actions: { ...inst().actions, favorite: false } }), true, null).find((x) => x.id === 'favorite')!.disabled).toBe(true)
  })
})

describe('start keys', () => {
  it('makes keys the server accepts and a new one each time', () => {
    const a = newStartKey()
    const b = newStartKey()
    expect(a).toMatch(START_KEY_RE)
    expect(b).toMatch(START_KEY_RE)
    expect(a).not.toBe(b)
    expect(newStartKey(() => 0.999999)).toMatch(START_KEY_RE)
  })

  it('gives each press a new key after a clear answer', () => {
    let n = 0
    const k = new PressKeys(() => `key-${++n}-padding`)
    const first = k.take('rent', 'offer-1')
    k.finish('rent', 'refused')
    expect(k.take('rent', 'offer-1')).not.toBe(first)
    k.finish('rent', 'done')
    expect(k.has('rent')).toBe(false)
  })

  it('keeps the key of a press that got no answer, so a repeat is the same press', () => {
    let n = 0
    const k = new PressKeys(() => `key-${++n}-padding`)
    const first = k.take('rent', 'offer-1')
    k.finish('rent', 'no_answer')
    expect(k.take('rent', 'offer-1')).toBe(first)
    k.finish('rent', 'busy')
    expect(k.take('rent', 'offer-1')).toBe(first)
  })

  it('does not carry a held key to a different thing (another offer, price or typed id)', () => {
    let n = 0
    const k = new PressKeys(() => `key-${++n}-padding`)
    const a = k.take('rent', 'offer-1:0.4')
    k.finish('rent', 'no_answer')
    expect(k.take('rent', 'offer-2:0.4')).not.toBe(a)
  })

  it('sorts outcomes: pending and unknown are never plain refusals', () => {
    expect(pressOutcome(null, { state: 'rented' })).toBe('done')
    expect(pressOutcome(null, { state: 'pending' })).toBe('pending')
    expect(pressOutcome({ status: 502, code: 'unknown', body: { state: 'unknown' } })).toBe('unknown')
    expect(pressOutcome({ status: 409, code: 'in_progress' })).toBe('busy')
    expect(pressOutcome({ status: 409, code: 'price_changed' })).toBe('refused')
    expect(pressOutcome({ status: 409, code: 'start_key_reused' })).toBe('refused')
    expect(pressOutcome({ status: 403, code: 'local_only' })).toBe('local_only')
    expect(pressOutcome(new Error('network'))).toBe('no_answer')
    expect(pressOutcome({ status: 502, code: 'network' })).toBe('no_answer')
    expect(pressOutcome({ status: 500, code: '500' })).toBe('no_answer')
    expect(pressOutcome({ status: 400, code: 'bad_request' })).toBe('refused')
  })

  it('has words for each of them', () => {
    expect(pressNote('unknown')).toMatch(/may exist/)
    expect(pressNote('no_answer')).toMatch(/not done twice/)
    expect(pressNote('busy')).toMatch(/still on its way/)
    expect(pressNote('local_only')).toBe(LOCAL_REASON)
    expect(pressNote('refused', 'The price changed.')).toBe('The price changed.')
  })
})

describe('what the money calls send', () => {
  const bodies: Record<string, unknown>[] = []
  let replies: { status: number; body: unknown }[] = []
  beforeEach(() => {
    bodies.length = 0
    replies = []
    vi.stubGlobal('document', { querySelector: () => null })
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init?: { body?: string }) => {
      bodies.push(init?.body ? JSON.parse(init.body) : {})
      const r = replies.shift()
      if (!r) throw new TypeError('network down')
      return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) }
    }))
  })
  afterEach(() => vi.unstubAllGlobals())

  it('rent: a fresh key per press, the same key after no answer, never a second key for the same lost press', async () => {
    const { rent, pressKeys } = await import('./useGpus')
    const o = offer(9)
    replies = [] // the network is down: no answer
    const a = await rent(o, 0.41, 'builtin', null, 200)
    expect(a.outcome).toBe('no_answer')
    replies = [{ status: 200, body: { state: 'rented', rental: { id: 1 }, message: 'Rented', repeat: true } }]
    const b = await rent(o, 0.41, 'builtin', null, 200)
    expect(b.outcome).toBe('done')
    expect(bodies).toHaveLength(2)
    expect(bodies[0].start_key).toBe(bodies[1].start_key)
    expect(bodies[0]).toMatchObject({ confirm: true, offer_id: 9, price: 0.41, template: 'builtin', disk_gb: 200 })
    expect(bodies[0].start_key as string).toMatch(START_KEY_RE)
    // pressed again after it was done: a new key
    replies = [{ status: 409, body: { error: 'price_changed', message: 'The price changed.' } }]
    const c = await rent(o, 0.41, 'builtin', null, 200)
    expect(c.outcome).toBe('refused')
    expect(bodies[2].start_key).not.toBe(bodies[1].start_key)
    replies = [{ status: 409, body: { error: 'gone', message: 'Gone.' } }]
    await rent(o, 0.41, 'builtin', null, 200)
    expect(bodies[3].start_key).not.toBe(bodies[2].start_key) // a clear refusal ends the press
    expect(pressKeys.has('rent')).toBe(false)
  })

  it('rent: 202 pending and 502 unknown are their own outcomes and end the press', async () => {
    const { rent } = await import('./useGpus')
    replies = [{ status: 202, body: { state: 'pending', label: 'x', message: 'Looking for it' } }]
    expect((await rent(offer(1), 0.4, 'builtin', null, 200)).outcome).toBe('pending')
    replies = [{ status: 502, body: { state: 'unknown', error: 'unknown', message: 'It may exist.' } }]
    const u = await rent(offer(2), 0.4, 'builtin', null, 200)
    expect(u.outcome).toBe('unknown')
  })

  it('rent: a 403 local_only is told apart from a refusal', async () => {
    const { rent } = await import('./useGpus')
    replies = [{ status: 403, body: { error: 'local_only', message: 'No.' } }]
    expect((await rent(offer(3), 0.4, 'builtin', null, 200)).outcome).toBe('local_only')
  })

  it('reboot, fleet-remove and ssh-key add carry a start key; a repeat after no answer keeps it, another kill takes a new one', async () => {
    const { rebootInstance, removeFromFleet, addSshKey } = await import('./useGpus')
    replies = []
    expect((await rebootInstance(1, false)).outcome).toBe('no_answer')
    replies = [{ status: 200, body: { ok: true, message: 'x' } }]
    await rebootInstance(1, false)
    expect(bodies[0].start_key).toBe(bodies[1].start_key)
    replies = []
    await rebootInstance(1, true)
    replies = []
    await rebootInstance(1, false)
    expect(bodies[2].start_key).not.toBe(bodies[3].start_key)
    replies = [{ status: 200, body: { ok: true, message: 'x' } }]
    await removeFromFleet(1)
    replies = [{ status: 200, body: { added: true, state: 'on_account', message: 'x' } }]
    await addSshKey()
    expect(bodies[4].start_key as string).toMatch(START_KEY_RE)
    expect(bodies[5].start_key as string).toMatch(START_KEY_RE)
  })

  it('rentals_unreadable and rent_open are refusals; another disk is another press', async () => {
    expect(pressOutcome({ status: 503, code: 'rentals_unreadable' })).toBe('refused')
    const { rent } = await import('./useGpus')
    replies = []
    await rent(offer(9), 0.41, 'builtin', null, 200)
    replies = []
    await rent(offer(9), 0.41, 'builtin', null, 300)
    expect(bodies[bodies.length - 2].start_key).not.toBe(bodies[bodies.length - 1].start_key)
    expect(bodies[bodies.length - 1].disk_gb).toBe(300)
  })

  it('rent_keys_full is a refusal', () => {
    expect(pressOutcome({ status: 503, code: 'rent_keys_full' })).toBe('refused')
  })

  it('start sends the status and price it showed; destroy sends the token, ticks, typed id and a key', async () => {
    const { startInstance, destroyInstance } = await import('./useGpus')
    replies = [{ status: 200, body: { ok: true, id: 1, started: true, message: 'Starting' } }]
    await startInstance(4242, { status: 'exited', dph_total: 0.45 })
    expect(bodies[0]).toMatchObject({ confirm: true, shown: { status: 'exited', dph_total: 0.45 } })
    const s: DestroyState = { ...DESTROY_START, phase: 'review', check: check(), acked: ['not_ours'], typed: '4242' }
    replies = [{ status: 200, body: { ok: true, id: 4242, message: 'Destroyed' } }]
    const r = await destroyInstance(4242, (key) => destroyBody(s, key), 'fp')
    expect(r.outcome).toBe('done')
    expect(bodies[1]).toMatchObject({ confirm: 'tok', acknowledged: ['not_ours'], typed: '4242' })
    expect(bodies[1].start_key as string).toMatch(START_KEY_RE)
  })
})

function check(over: Partial<DestroyCheck> = {}): DestroyCheck {
  return {
    instance: { id: 4242, label: 'rig', machine_id: 777, gpu_name: 'RTX 5090', num_gpus: 1, status: 'running', per_hour: 0.45, ours: false },
    refusals: [], warnings: [{ code: 'not_ours', text: 'Not rented by this app.' }, { code: 'not_downloaded', text: 'A run is not downloaded.' }], confirm: 'tok', expires_in: 600, message: 'm', ...over
  }
}

describe('the destroy steps', () => {
  const reviewed = (c = check()): DestroyState => destroyReducer(destroyReducer(DESTROY_START, { type: 'check' }), { type: 'checked', check: c })

  it('goes check, review, ticks, typed id, destroy', () => {
    let s = destroyReducer(DESTROY_START, { type: 'check' })
    expect(s.phase).toBe('checking')
    expect(canDestroy(s)).toBe(false)
    s = destroyReducer(s, { type: 'checked', check: check() })
    expect(s.phase).toBe('review')
    expect(canDestroy(s)).toBe(false)
    expect(destroyWhyNot(s)).toBe('Tick what is lost: 2 left.')
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: true })
    s = destroyReducer(s, { type: 'ack', code: 'not_downloaded', on: true })
    expect(destroyWhyNot(s)).toBe('Type 4242 to confirm.')
    s = destroyReducer(s, { type: 'type', text: '4241' })
    expect(canDestroy(s)).toBe(false)
    s = destroyReducer(s, { type: 'type', text: ' 4242 ' })
    expect(canDestroy(s)).toBe(true)
    expect(destroyWhyNot(s)).toBe('')
    s = destroyReducer(s, { type: 'destroy' })
    expect(s.phase).toBe('destroying')
    expect(destroyReducer(s, { type: 'destroyed', message: 'Destroyed.' })).toMatchObject({ phase: 'done', message: 'Destroyed.' })
  })

  it('un-ticking takes it off again', () => {
    let s = reviewed()
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: true })
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: false })
    expect(s.acked).toEqual([])
  })

  it('a refusal means there is no confirm and nothing can be destroyed', () => {
    const c = check({ refusals: [{ code: 'active_send', text: 'A send is under way to it.' }], confirm: null, warnings: [] })
    let s = reviewed(c)
    s = destroyReducer(s, { type: 'type', text: '4242' })
    expect(canDestroy(s)).toBe(false)
    expect(destroyWhyNot(s)).toBe('A send is under way to it.')
    expect(destroyReducer(s, { type: 'destroy' }).phase).toBe('review')
  })

  it('a check with no warnings still needs the typed id', () => {
    let s = reviewed(check({ warnings: [] }))
    expect(canDestroy(s)).toBe(false)
    s = destroyReducer(s, { type: 'type', text: '4242' })
    expect(canDestroy(s)).toBe(true)
  })

  it('a server "acknowledge" keeps the review; "changed" or "confirm" makes the check old', () => {
    let s = reviewed()
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: true })
    s = destroyReducer(s, { type: 'ack', code: 'not_downloaded', on: true })
    s = destroyReducer(s, { type: 'type', text: '4242' })
    const ack = destroyReducer(destroyReducer(s, { type: 'destroy' }), { type: 'failed', error: 'Confirm what is lost first.', code: 'acknowledge' })
    expect(ack.phase).toBe('review')
    expect(ack.stale).toBe(false)
    expect(canDestroy(ack)).toBe(true)
    const changed = destroyReducer(destroyReducer(s, { type: 'destroy' }), { type: 'failed', error: 'It changed.', code: 'changed' })
    expect(changed.stale).toBe(true)
    expect(canDestroy(changed)).toBe(false)
    expect(destroyWhyNot(changed)).toBe('Check the instance again.')
    const again = destroyReducer(changed, { type: 'check' })
    expect(again).toMatchObject({ phase: 'checking', acked: [], typed: '', stale: false })
  })

  it('a press with no answer leaves the review as it was (the same press can be repeated)', () => {
    let s = reviewed()
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: true })
    const n = destroyReducer(s, { type: 'note', error: 'No answer came.' })
    expect(n.phase).toBe('review')
    expect(n.acked).toEqual(['not_ours'])
    expect(n.stale).toBe(false)
  })

  it('builds the body from the token, the ticks and the typed id', () => {
    let s = reviewed()
    s = destroyReducer(s, { type: 'ack', code: 'not_ours', on: true })
    s = destroyReducer(s, { type: 'type', text: ' 4242' })
    expect(destroyBody(s, 'abcdefgh')).toEqual({ confirm: 'tok', start_key: 'abcdefgh', acknowledged: ['not_ours'], typed: '4242' })
  })

  it('a failed check goes back to idle with the error', () => {
    expect(destroyReducer(DESTROY_START, { type: 'check_failed', error: 'vast.ai could not be read' })).toMatchObject({ phase: 'idle', error: 'vast.ai could not be read' })
  })
})

describe('reboot and update', () => {
  it('asks to end the run only after the server said a run is going', () => {
    const i = inst({ fleet: { ...inst().fleet!, run: { job: 'krea-1', stage: 'training', step: 10, total: 100, running: true, eta: 5 } } })
    expect(rebootAsk(i, false).kind).toBe('plain')
    const k = rebootAsk(i, true)
    expect(k.kind).toBe('kill')
    expect(k.text).toContain('krea-1')
    expect(isRunGoing({ status: 409, code: 'run_going' })).toBe(true)
    expect(isRunGoing({ status: 409, code: 'refused' })).toBe(false)
  })

  const plan = (over = {}) => ({ current: { version: '4.98.0', commit: 'a' }, latest: { version: '4.100.0', commit: 'b' }, branch: 'main', behind: 3, ahead: 0, changed_count: 0, changed: [], unfinished: false, checkout: false, up_to_date: false, can_update: true, ...over })

  it('says it when up to date and when files changed there', () => {
    expect(updateLines(plan({ up_to_date: true, can_update: false }))).toEqual(['Already on the newest Trainer (4.98.0).'])
    const l = updateLines(plan({ changed_count: 8, changed: ['a.py', 'b.py'] }))
    expect(l[0]).toBe('4.98.0 to 4.100.0, 3 changes behind.')
    expect(l[1]).toContain('8 files changed there: a.py, b.py, ...')
    expect(updateNeedsDiscard(plan())).toBe(false)
    expect(updateNeedsDiscard(plan({ changed_count: 1 }))).toBe(true)
    expect(updateNeedsDiscard(plan({ unfinished: true }))).toBe(true)
  })
})

describe('cards from the Fleet topic', () => {
  const topic: FleetTopic = {
    available: true,
    instances: [{ id: 4242, label: 'rig', gpu: 'RTX 5090', dph: 0.45, state: 'running', trainer: '4.101.0', capability: 'full', age: 2, job: 'krea-1', error: null }],
    runs: { 'fleet:krea-key': { state: 'running', step: 600, total: 2000, loss: 0.1, eta: 3600, stage: 'training', instance: 4242, label: 'rig' }, 'fleet:old': { state: 'finished', step: 1, total: 1, loss: null, eta: null, stage: null, instance: 4242, label: 'rig' } }
  }

  it('finds the running run of an instance for the link, and none when it is not known', () => {
    expect(runIdFor(topic, 4242)).toBe('fleet:krea-key')
    expect(runIdFor(topic, 1)).toBeNull()
    expect(runIdFor(null, 4242)).toBeNull()
    expect(runIdFor({ available: false }, 4242)).toBeNull()
  })

  it('lays the live state, job and version over the list and leaves other instances alone', () => {
    const list = [inst(), inst({ id: 7, fleet: null, in_fleet: false })]
    const out = overlayFleet(list, topic)
    expect(out[0].fleet).toMatchObject({ state: 'running', trainer: { version: '4.101.0' }, run: { job: 'krea-1', running: true } })
    expect(out[1]).toBe(list[1])
    expect(overlayFleet(list, null)).toBe(list)
    expect(overlayFleet(list, { available: false })).toBe(list)
  })

  it('does not overwrite an update in progress', () => {
    const upd = inst({ fleet: { ...inst().fleet!, state: 'updating', updating: true } })
    expect(overlayFleet([upd], topic)[0].fleet!.state).toBe('updating')
  })

  it('takes progress from the topic for the card', () => {
    const i = overlayFleet([inst()], topic)[0]
    const r = runLine(i, topic)!
    expect(r.job).toBe('krea-1')
    expect(r.progress).toBe('step 600 of 2000')
    expect(r.frac).toBeCloseTo(0.3)
    expect(r.eta).toBe(3600)
    expect(runLine(inst(), null)).toBeNull()
  })

  it('names the state: stopped, stopping, gone, updating, training', () => {
    expect(stateLook(inst({ stopped: true, up: false })).label).toBe('Stopped')
    expect(stateLook(inst({ stopping: true })).label).toBe('Stopping')
    expect(stateLook(inst({ on_account: false })).tone).toBe('danger')
    expect(stateLook(inst({ update_job: { state: 'going', message: '', started: 1, ended: null } })).label).toBe('Updating')
    expect(stateLook(overlayFleet([inst()], topic)[0])).toEqual({ label: 'Training', tone: 'accent' })
    expect(stateLook(inst({ in_fleet: false, fleet: null })).label).toBe('Running')
  })
})

describe('offers: fit order and marks', () => {
  it('puts the recommended one first, then favorites, then the rest in the server order', () => {
    const list = [offer(1), offer(2, { favorite: true }), offer(3), offer(4, { favorite: true, recommended: true, within_margin: true }), offer(5, { favorite: true })]
    expect(orderOffers(list).map((o) => o.id)).toEqual([4, 2, 5, 1, 3])
    expect(list.map((o) => o.id)).toEqual([1, 2, 3, 4, 5]) // not changed in place
  })

  it('says the 15% rule on each', () => {
    expect(marginMark(offer(1, { favorite: true, within_margin: true }), 0.15)).toBe('Favorite, within 15% of the cheapest')
    expect(marginMark(offer(1, { favorite: true, within_margin: false }), 0.15)).toBe('Favorite, more than 15% dearer than the cheapest')
    expect(marginMark(offer(1, { recommended: true }), 0.15)).toContain('automatic pick')
    expect(marginMark(offer(1), 0.15)).toBe('')
  })

  it('shows "fit unknown" as unknown, never as fits', () => {
    expect(fitBadge(offer(1, { fit: { level: 'unknown', text: 'Not estimated for a race.' } }))).toMatchObject({ label: 'Fit unknown', tone: 'neutral', title: 'Not estimated for a race.' })
    expect(fitBadge(offer(1))).toMatchObject({ label: 'Fits', tone: 'ok' })
    expect(fitBadge(offer(1, { fit: null }))).toBeNull()
    expect(needsText({ family: 'f', vram_gb: null, disk_gb: 180, unknown: 'Not estimated for a race.', basis: '', block_swap: null })).toContain('whether each fits is unknown')
    expect(needsText({ family: 'f', vram_gb: 23.6, disk_gb: 180, unknown: null, basis: '', block_swap: 4 })).toBe('This run needs at least 23 GB of video memory and 180 GB of disk, with 4 blocks swapped.')
    expect(needsText(null)).toBe('')
  })

  it('gates the Rent button: not on a remote device, not when it cannot be rented, not with a rent still open', () => {
    expect(rentGate(offer(1), true, false).disabled).toBe(false)
    expect(rentGate(offer(1), false, false)).toEqual({ disabled: true, reason: LOCAL_REASON })
    expect(rentGate(offer(1, { can_rent: false, why_not: 'Reserved: rent it on vast.ai' }), true, false).reason).toBe('Reserved: rent it on vast.ai')
    expect(rentGate(offer(1), true, true).disabled).toBe(true)
  })
})

describe('a rented and a destroyed instance on the page', () => {
  it('draws a starting card for a rented id that is not listed yet, first in the list, and none once it is listed', () => {
    const out = applyOverrides([inst()], { 99: 'RTX 4090' }, [])
    expect(out.map((i) => i.id)).toEqual([99, 4242])
    expect(out[0]).toMatchObject({ placeholder: true, gpu_name: 'RTX 4090' })
    expect(stateLook(out[0])).toEqual({ label: 'Starting', tone: 'accent' })
    expect(Object.values(out[0].actions).some(Boolean)).toBe(false)
    expect(applyOverrides([inst({ id: 99 })], { 99: 'x' }, []).filter((i) => i.placeholder)).toEqual([])
    expect(placeholderInstance(5).status).toBe('starting')
  })
  it('takes a destroyed id out at once even while the list still names it, and draws no card for it', () => {
    expect(applyOverrides([inst(), inst({ id: 7 })], {}, [4242]).map((i) => i.id)).toEqual([7])
    expect(applyOverrides([], { 5: '' }, [5])).toEqual([])
  })
  it('stops waiting for a rented id once listed or after a minute', () => {
    expect(settledPending([1, 2], { 2: 1000, 3: 1000 }, 2000)).toEqual([2])
    expect(settledPending([], { 3: 1000 }, 1000 + STARTING_GIVE_UP_MS + 1)).toEqual([3])
  })
  it('the page store marks and forgets', async () => {
    const { markStarting, markDestroyed, forgetOverrides, getOverrides } = await import('./useGpus')
    markStarting(11, 'L40')
    expect(getOverrides().pending).toEqual({ 11: 'L40' })
    markDestroyed(12)
    expect(getOverrides().removed).toEqual([12])
    markDestroyed(11) // destroyed before it was ever listed: no starting card either
    expect(getOverrides().pending).toEqual({})
    forgetOverrides([], [12])
    expect(getOverrides().removed).toEqual([11])
    forgetOverrides([], [11])
    expect(getOverrides().removed).toEqual([])
    expect(getOverrides().removedSince).toEqual({})
  })
  it('shows a destroyed id again after its hiding time, with its real state', () => {
    expect(applyOverrides([inst()], {}, [4242], { 4242: 1000 }, 1000 + REMOVED_HOLD_MS).map((i) => i.id)).toEqual([])
    expect(applyOverrides([inst()], {}, [4242], { 4242: 1000 }, 1000 + REMOVED_HOLD_MS + 1).map((i) => i.id)).toEqual([4242])
    expect(removedExpired(4242, { 4242: 1000 }, 1000 + REMOVED_HOLD_MS + 1)).toBe(true)
    // forgotten once not listed any more, or once expired
    expect(releasedRemoved([1, 2, 3], { 1: 0, 2: 0, 3: 0 }, [2, 3], REMOVED_HOLD_MS + 1)).toEqual([1, 2, 3])
    expect(releasedRemoved([1, 2], { 1: 0, 2: 0 }, [2], 1000)).toEqual([1])
  })
  it('remembers at most REMOVED_MAX destroyed ids, the newest', async () => {
    const { markDestroyed, getOverrides, forgetOverrides } = await import('./useGpus')
    forgetOverrides([], getOverrides().removed)
    for (let id = 1000; id < 1000 + REMOVED_MAX + 5; id++) markDestroyed(id)
    const r = getOverrides().removed
    expect(r).toHaveLength(REMOVED_MAX)
    expect(r[r.length - 1]).toBe(1000 + REMOVED_MAX + 4)
    expect(Object.keys(getOverrides().removedSince)).toHaveLength(REMOVED_MAX)
    forgetOverrides([], r)
  })
})

describe('chainedPoll', () => {
  function fake() {
    const timers = new Map<number, () => void>()
    let n = 0
    return {
      timers,
      sched: { set: (f: () => void) => { timers.set(++n, f); return n }, clear: (h: unknown) => { timers.delete(h as number) } },
      fire: () => { const [id, f] = [...timers][0]; timers.delete(id); f() }
    }
  }
  const settle = () => new Promise((r) => setTimeout(r, 0))
  it('never starts a request while one is in flight, and waits the gap after each answer', async () => {
    const t = fake()
    let inFlight = 0, maxInFlight = 0, calls = 0
    const release: Array<() => void> = []
    const stop = chainedPoll(() => {
      calls++; inFlight++; maxInFlight = Math.max(maxInFlight, inFlight)
      return new Promise<void>((res) => release.push(() => { inFlight--; res() }))
    }, 3000, t.sched)
    expect(t.timers.size).toBe(1)
    t.fire()
    expect(calls).toBe(1)
    expect(t.timers.size).toBe(0) // slow answer: no second timer, no second request
    await settle()
    expect(calls).toBe(1)
    release[0]()
    await settle()
    expect(t.timers.size).toBe(1) // the next ask is timed from the answer
    t.fire()
    expect(calls).toBe(2)
    expect(maxInFlight).toBe(1)
    stop()
    release[1]()
    await settle()
    expect(t.timers.size).toBe(0)
  })
  it('tries again after a failure, and stops when the step says done', async () => {
    const t = fake()
    const results: Array<Error | boolean> = [new Error('down'), false, true]
    let calls = 0
    chainedPoll(async () => { const r = results[calls++]; if (r instanceof Error) throw r; return r }, 3000, t.sched)
    for (let i = 0; i < 3; i++) { t.fire(); await settle() }
    expect(calls).toBe(3)
    expect(t.timers.size).toBe(0)
  })
})

describe('the rent lock', () => {
  it('locks while sending and while the outcome is unsettled, and not after a clear answer', () => {
    expect(rentLockAfter('sending')).toBe(RENT_SENDING)
    for (const o of ['pending', 'unknown', 'no_answer', 'busy'] as const) expect(rentLockAfter(o)).toBe(RENT_UNSETTLED)
    for (const o of ['done', 'refused', 'local_only'] as const) expect(rentLockAfter(o)).toBeNull()
    expect(rentLockAfter('refused', 'rent_open')).toBeNull()
  })
  it('disables every Rent with the lock reason, ahead of the other reasons', () => {
    expect(rentGate(offer(1), true, false, RENT_SENDING)).toEqual({ disabled: true, reason: RENT_SENDING })
    expect(rentGate(offer(1), true, false, null).disabled).toBe(false)
  })
  it('knows the server rent_open refusal', () => {
    expect(isRentOpen({ status: 409, code: 'rent_open' })).toBe(true)
    expect(isRentOpen({ status: 409, code: 'busy' })).toBe(false)
    expect(pressOutcome({ status: 409, code: 'rent_open' })).toBe('refused')
  })
  it('the page-wide lock store keeps its value and tells listeners', async () => {
    const { setRentLock, getRentLock } = await import('./useGpus')
    setRentLock(RENT_UNSETTLED)
    expect(getRentLock()).toBe(RENT_UNSETTLED)
    setRentLock(null)
    expect(getRentLock()).toBeNull()
  })
})

describe('filters', () => {
  const def = (key: string, group: string): FilterDef => ({ key, group, label: key, kind: 'min', unit: '', lo: null, hi: null, step: null, default: null, hint: '', options: [] })
  it('groups in the server order and puts an unknown group last', () => {
    const g = groupFilters([def('a', 'Disk'), def('b', 'Price'), def('c', 'Disk'), def('d', 'Strange')], ['Price', 'Disk'])
    expect(g.map((x) => [x.group, x.items.map((i) => i.key)])).toEqual([['Price', ['b']], ['Disk', ['a', 'c']], ['Strange', ['d']]])
  })
  it('counts what differs from the defaults', () => {
    const defs = [def('disk', 'Disk'), def('gpu_name', 'GPU')]
    expect(changedCount(defs, { disk: 200, gpu_name: [] }, { disk: 200, gpu_name: [] })).toBe(0)
    expect(changedCount(defs, { disk: 300, gpu_name: ['L40'] }, { disk: 200, gpu_name: [] })).toBe(2)
  })
})

describe('spend alerts', () => {
  const spend = (budget: number, low: number, today: number | null): SpendAnswer => ({
    periods: [{ name: 'Today', days: 1, estimated: today, billed: null }], instances: [], runs: [], lines: [], billed: false, charges_error: null, settings: { daily_budget: budget, low_hours: low }, alerts_note: 'These are alerts, not a cap.'
  })
  it('warns when the credit lasts under the hours set and when today is over the budget', () => {
    const n = spendNotes({ credit: 3, hours_left: 5, burn: {} }, spend(10, 12, 11.5))
    expect(n.map((x) => x.id)).toEqual(['low', 'budget'])
    expect(n[0].text).toContain('under the 12 h you set')
    expect(n[1].text).toContain('$11.50')
  })
  it('says nothing when nothing is set or nothing is crossed, and a used-up credit always', () => {
    expect(spendNotes({ credit: 30, hours_left: 100, burn: {} }, spend(0, 0, 50))).toEqual([])
    expect(spendNotes({ credit: 30, hours_left: 100, burn: {} }, spend(10, 12, 3))).toEqual([])
    expect(spendNotes({ credit: 0, hours_left: 0, burn: {} }, null).map((x) => x.id)).toEqual(['empty'])
  })
})

describe('automation', () => {
  it('lists the download kinds with their mode, states defaulting to automatic', () => {
    const rows = downloadRows({ download: { logs: 'during', probes: 'end' }, every: 300, kinds: { logs: 'Logs', probes: 'Probes', states: 'State' }, modes: { off: 'Never' }, states_modes: { auto: 'Auto' }, folder: '', going: [] })
    expect(rows).toEqual([{ kind: 'logs', label: 'Logs', mode: 'during' }, { kind: 'probes', label: 'Probes', mode: 'end' }, { kind: 'states', label: 'State', mode: 'auto' }])
  })
  it('puts a watch and an event in a sentence and merges events by seq', () => {
    expect(watchText({ id: 'w1', metric: 'face_ema', op: 'below', value: 0.5, job: 'krea', instance: 4242, repeat: false, note: 'check' })).toBe('face ema below 0.5 (job krea, instance 4242), once: check')
    expect(eventText({ seq: 1, kind: 'run_failed', job: 'krea', instance: 4242, error: 'out of memory' })).toBe('Run failed: krea, instance 4242, out of memory')
    expect(eventText({ seq: 2, kind: 'watch', metric: 'loss', op: 'above', value: 1, actual: 1.4 })).toBe('A watch fired: loss above 1 (now 1.4)')
    const held = [{ seq: 1 }, { seq: 2 }]
    expect(mergeEvents(held, [{ seq: 2 }, { seq: 3 }]).map((e) => e.seq)).toEqual([1, 2, 3])
    expect(mergeEvents(held, [{ seq: 3 }, { seq: 4 }], 3).map((e) => e.seq)).toEqual([2, 3, 4])
  })
})
