// @vitest-environment happy-dom
// Phase 6 web: runs on vast.ai instances (remote states in words, a picture that answers 202 pending, start keys) and the
// Fleet queue (grouping, reorder deltas, plan and add bodies, the confirm flows).
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError } from './api'
import {
  agoText, awaitFile, connectionLine, downloadLine, isFleetFileUrl, kindsToSend, KeyHolder, newStartKey, OLD_PHRASE, probeFile, remoteNotes,
  START_KEY_OK, stopLine
} from './remoteModel'
import { clearBlocked, deltaTo, fleetCalls, groupQueue, planBody, planSummary, removePlanSummary, stepDelta, type FleetEntry, type FleetQueue } from './fleetQueueModel'
import { buildItems, overlayFleet, removeItem, staysRunning, subLine, tickable } from './runsModel'
import { fleetKey } from './remoteModel'
import type { RunRow } from './runTypes'

afterEach(() => vi.unstubAllGlobals())

const json = (status: number, body: unknown, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', ...headers } })

describe('the remote states in words', () => {
  it('says what the connection is and when it was last seen', () => {
    expect(connectionLine({ connection: 'live', stale_since: null }, 1000)).toBe('Live')
    expect(connectionLine({ connection: 'stale', stale_since: 940 }, 1000)).toBe('Not updated lately, last seen 1 min ago')
    expect(connectionLine({ connection: 'unreachable', stale_since: 700 }, 1000)).toBe('Unreachable, last seen 5 min ago')
    expect(connectionLine({ connection: 'instance_gone', stale_since: null }, 1000)).toBe('The instance is gone')
    expect(agoText(998, 1000)).toBe('just now')
  })
  it('an old Trainer gets the update note, a mismatch the folder note, a gone instance the server note', () => {
    const base = { capability: 'full', identity: 'ok', connection: 'live', note: null } as const
    expect(remoteNotes({ ...base, capability: 'old' })[0]).toContain(OLD_PHRASE)
    expect(remoteNotes({ ...base, capability: 'old', note: `${OLD_PHRASE}: only the summary.` })).toHaveLength(1)
    expect(remoteNotes({ ...base, identity: 'mismatch' })[0]).toContain('another run')
    expect(remoteNotes({ ...base, connection: 'instance_gone', note: 'The instance is gone.' })).toEqual(['The instance is gone.'])
    expect(remoteNotes(base)).toEqual([])
  })
  it('shows the last stop and the download', () => {
    expect(stopLine(null, 1)).toBeNull()
    expect(stopLine({ state: 'sending', error: null, reply: null, at: 1 }, 1)?.text).toContain('sending')
    expect(stopLine({ state: 'sent', error: null, reply: 'stopping', at: 1 }, 1)?.text).toContain('stopping')
    expect(stopLine({ state: 'refused', error: 'no such job', reply: null, at: 1 }, 1)).toMatchObject({ tone: 'err' })
    expect(downloadLine({ state: 'running', files_done: 2, files_total: 10, bytes_done: null, bytes_total: null, kinds: ['logs'], error: null, manual: true })).toBe('Downloading (logs): 2 of 10 files')
    expect(downloadLine({ state: 'failed', files_done: 0, files_total: 1, bytes_done: 0, bytes_total: 0, kinds: null, error: 'disk full', manual: true })).toContain('disk full')
    expect(downloadLine({ state: 'done', files_done: 1, files_total: 1, bytes_done: null, bytes_total: null, kinds: ['best'], error: null, manual: true, to: 'drive' })).toBe('Uploaded to Google Drive (best): 1 of 1 files')
  })
  it('sends states only on its own', () => {
    expect(kindsToSend(['logs', 'states'])).toEqual(['states'])
    expect(kindsToSend(['samples', 'logs'])).toEqual(['logs', 'samples'])
  })
})

describe('a file the relay has not fetched yet', () => {
  const url = '/api/v1/runs/fleet%3Aabc/files/samples/a.png'
  it('knows a fleet file url', () => {
    expect(isFleetFileUrl(url)).toBe(true)
    expect(isFleetFileUrl('/api/v1/runs/history%3Ax/files/a.png')).toBe(false)
  })
  it('asks again after Retry-After on 202, then is ready on 200', async () => {
    const answers = [json(202, { error: 'pending', retry_after: 2, queued: true }, { 'Retry-After': '2' }), json(202, { error: 'pending', waiting_for_download: true }), new Response('x', { status: 200 })]
    const fetchFn = vi.fn(async () => answers.shift()!)
    const sleeps: number[] = []
    const seen: string[] = []
    const o = await awaitFile(url, { fetchFn: fetchFn as unknown as typeof fetch, sleep: async (ms) => { sleeps.push(ms) }, onPending: (i) => seen.push(i.waitingForDownload ? 'wait' : i.queued ? 'queued' : 'fetching') })
    expect(o).toEqual({ state: 'ready' })
    expect(fetchFn).toHaveBeenCalledTimes(3)
    expect(sleeps).toEqual([2000, 2000])
    expect(seen).toEqual(['queued', 'wait'])
  })
  it('shows a 503 as failed with its text, and a 404 as refused', async () => {
    const f503 = vi.fn(async () => json(503, { error: 'failed', message: 'The instance did not send it.', retry_after: 30 }))
    expect(await awaitFile(url, { fetchFn: f503 as unknown as typeof fetch })).toEqual({ state: 'failed', message: 'The instance did not send it.', retryAfter: 30 })
    const f404 = vi.fn(async () => json(404, { error: 'run', message: 'Download the run instead.' }))
    expect(await probeFile(url, f404 as unknown as typeof fetch)).toEqual({ state: 'refused', message: 'Download the run instead.' })
  })
  it('gives up after the wait limit and stops when aborted', async () => {
    const f = vi.fn(async () => json(202, { error: 'pending' }))
    expect(await awaitFile(url, { fetchFn: f as unknown as typeof fetch, sleep: async () => undefined, maxWaitMs: 5000 })).toEqual({ state: 'timeout' })
    const ctl = new AbortController()
    ctl.abort()
    expect(await awaitFile(url, { fetchFn: f as unknown as typeof fetch, signal: ctl.signal })).toEqual({ state: 'aborted' })
  })
})

describe('start keys', () => {
  it('makes keys the server accepts, a new one each time', () => {
    const a = newStartKey()
    expect(a).toMatch(START_KEY_OK)
    expect(newStartKey()).not.toBe(a)
  })
  it('keeps a key over a lost connection and drops it once the server answered', async () => {
    const h = new KeyHolder()
    const seen: string[] = []
    await expect(h.run(async (k) => { seen.push(k); throw new TypeError('network') })).rejects.toThrow()
    await h.run(async (k) => { seen.push(k) })
    await expect(h.run(async (k) => { seen.push(k); throw new ApiError(409, 'refused', 'no') })).rejects.toThrow()
    await h.run(async (k) => { seen.push(k) })
    await expect(h.run(async (k) => { seen.push(k); throw new ApiError(409, 'in_progress', 'busy') })).rejects.toThrow()
    await h.run(async (k) => { seen.push(k) })
    expect(seen[0]).toBe(seen[1])
    expect(seen[2]).not.toBe(seen[1])
    expect(seen[3]).not.toBe(seen[2])
    expect(seen[4]).toBe(seen[5])
  })
})

const entry = (id: string, position: number, extra: Partial<FleetEntry> = {}): FleetEntry => ({ id, job: `job_${id}`, position, steps: 2000, ...extra })
const queue = (): FleetQueue => ({
  paused: false, starting: [], recent: [], looking: false, looked: null,
  waiting: [entry('a', 1), entry('b', 2, { instance: 7 }), entry('c', 3), entry('d', 4, { instance: 7 })],
  instances: [{ id: 7, label: 'big', gpu: 'RTX 5090', dph: 0.5, state: 'running', accept: true, own_queue: null }, { id: 8, label: null, gpu: null, dph: null, state: 'gone', accept: true, own_queue: null }],
  by_instance: { any: ['a', 'c'], '7': ['b', 'd'], '8': [] }
})

describe('the Fleet queue as a list', () => {
  it('groups by instance and leaves out empty ones', () => {
    const g = groupQueue(queue())
    expect(g.map((x) => [x.id, x.entries.map((e) => e.id)])).toEqual([['any', ['a', 'c']], ['7', ['b', 'd']]])
    expect(g[1].title).toBe('Instance 7, big')
  })
  it('says why the instance\'s own queue paused', () => {
    const q = queue()
    q.instances[0].queue_stopped = { job: 'other', error: 'Not started: no disk space' }
    expect(groupQueue(q)[1].note).toBe('The queue there paused because other could not start. No disk space. These wait until that is solved.')
    q.by_instance['7'] = []
    q.waiting = []
    expect(groupQueue(q).map((g) => [g.id, g.note])).toEqual([['7', 'The queue there paused because other could not start. No disk space.']])
  })
  it('shows a run tied to an instance that was taken out of the Fleet, so it can be removed', () => {
    const q = queue()
    q.waiting.push(entry('e', 5, { instance: 9 }))
    const g = groupQueue(q)
    expect(g.flatMap((x) => x.entries.map((e) => e.id)).sort()).toEqual(['a', 'b', 'c', 'd', 'e'])
    expect(g[2]).toMatchObject({ title: 'Instance 9', note: 'This instance was taken out of the Fleet: these will not start.' })
  })
  it('moves by a delta in the whole list, also inside one group', () => {
    const q = queue()
    expect(deltaTo(q.waiting, 'a', 'c')).toBe(2)
    expect(deltaTo(q.waiting, 'd', 'b')).toBe(-2)
    expect(deltaTo(q.waiting, 'a', 'a')).toBeNull()
    const [any] = groupQueue(q)
    expect(stepDelta(q.waiting, any.entries, 'a', 1)).toBe(2)
    expect(stepDelta(q.waiting, any.entries, 'a', -1)).toBeNull()
  })
  it('says why clear is off, and summarizes plans', () => {
    expect(clearBlocked({ ...queue(), waiting: [] })).toBe('Nothing is waiting')
    expect(clearBlocked(queue())).toBe('')
    const plan = { plan: 'p', entries: [{ id: 'x', job: 'j' }, { id: 'y', job: 'k' }], uploads: [{ path: 'F:/d', size: 1, kind: 'folder' }], upload_bytes: 1, upload_text: '1 item, 1 B in all', needs_confirm: true, uploads_hash: 'h' }
    expect(planSummary(plan)).toContain('2 runs will be added')
    expect(planSummary(plan)).toContain('uploaded first')
    const rp = removePlanSummary({ runs: [{ key: 'a', job: 'a', instance: 1, folder: '', mb: 10, skip: '' }, { key: 'b', job: 'b', instance: 1, folder: '', mb: 5, skip: 'still going' }], total_mb: 15, plan_hash: 'x' })
    expect([rp.removable.length, rp.skipped.length, rp.mb]).toEqual([1, 1, 10])
  })
  it('builds the plan body from what was filled in', () => {
    expect(planBody({ source: 'draft', id: 'd1', rev: 4 }, { job: ' ', set: '', push: [' '] })).toEqual({ source: 'draft', id: 'd1', rev: 4 })
    expect(planBody({ source: 'file', path: 'a.yaml' }, { job: 'j', set: 'steps=10\n\nlr=1', instance: 7, push: ['F:/d'], split: true, parts: 0 }))
      .toEqual({ source: 'file', path: 'a.yaml', job: 'j', set: ['steps=10', 'lr=1'], instance: 7, push: ['F:/d'], split: true })
  })
})

describe('the Fleet calls send what the contract says', () => {
  function serve(answer: (path: string, body: Record<string, unknown>) => Response) {
    const calls: { path: string; method: string; body: Record<string, unknown> }[] = []
    vi.stubGlobal('fetch', vi.fn(async (p: string, init?: RequestInit) => {
      const body = init?.body ? JSON.parse(String(init.body)) : {}
      calls.push({ path: p, method: init?.method ?? 'GET', body })
      return answer(p, body)
    }))
    return calls
  }
  it('clear sends the confirm, the count seen and a start key', async () => {
    const calls = serve(() => json(200, { cleared: 3, ...queue() }))
    await fleetCalls.clear(new KeyHolder(), 3)
    expect(calls[0].path).toBe('/api/v1/fleet/queue/clear')
    expect(calls[0].body).toMatchObject({ confirm: true, expect: 3 })
    expect(calls[0].body.start_key).toMatch(START_KEY_OK)
  })
  it('clear: 409 changed is an ApiError the page answers by reloading', async () => {
    serve(() => json(409, { error: 'changed', message: 'The queue changed.' }))
    await expect(fleetCalls.clear(new KeyHolder(), 3)).rejects.toMatchObject({ code: 'changed', status: 409 })
  })
  it('move, remove, forget, report, download each carry their own key', async () => {
    const calls = serve(() => json(200, {}))
    const keys = new KeyHolder()
    await fleetCalls.move(keys, 'a', -1)
    await fleetCalls.remove(keys, 'a')
    await fleetCalls.forget(keys, 'k1')
    await fleetCalls.report(keys, 'k1')
    await fleetCalls.download(keys, 'k1', ['logs'])
    expect(calls.map((c) => c.path)).toEqual([
      '/api/v1/fleet/queue/entries/a/move', '/api/v1/fleet/queue/entries/a/remove', '/api/v1/fleet/runs/k1/forget', '/api/v1/fleet/runs/k1/report', '/api/v1/fleet/runs/k1/download'
    ])
    expect(calls[0].body).toMatchObject({ delta: -1 })
    expect(calls[4].body).toMatchObject({ kinds: ['logs'] })
    const used = calls.map((c) => c.body.start_key as string)
    expect(used.every((k) => START_KEY_OK.test(k))).toBe(true)
    expect(new Set(used).size).toBe(5)
  })
  it('add sends the plan, the uploads hash and the confirm only when there are uploads', async () => {
    const calls = serve(() => json(200, { queued: ['x'], ...queue() }))
    const base = { plan: 'p1', entries: [], uploads: [], upload_bytes: 0, upload_text: '', needs_confirm: false, uploads_hash: 'h' }
    await fleetCalls.add(new KeyHolder(), base)
    await fleetCalls.add(new KeyHolder(), { ...base, needs_confirm: true })
    expect(Object.keys(calls[0].body).sort()).toEqual(['plan', 'start_key'])
    expect(calls[1].body).toMatchObject({ plan: 'p1', uploads_hash: 'h', confirm_uploads: true })
  })
  it('remove with files confirms with the plan hash', async () => {
    const calls = serve(() => json(200, { removed: [], failed: [] }))
    await fleetCalls.removeRuns(new KeyHolder(), ['a', 'b'], 'hash1')
    expect(calls[0].path).toBe('/api/v1/fleet/runs/remove')
    expect(calls[0].body).toMatchObject({ keys: ['a', 'b'], confirm: true, plan_hash: 'hash1' })
  })
})

describe('vast.ai rows in the Runs list', () => {
  const fleetRow = (extra: Partial<RunRow> = {}): RunRow => ({
    id: 'fleet:k1', kind: 'fleet', job: 'j', label: '', name: 'j', state: 'running', interrupted: false, step: null, total: null,
    where: { place: 'vast.ai', detail: 'RTX 5090' }, adapter: '', lr: null, model: '', best: null, last: null, started: 1, updated: 1, error: null,
    experiment: null, files: false, remote: { instance: 4242, label: 'big', connection: 'live', capability: 'full', stale_since: null }, ...extra
  })
  const topic = { available: true, runs: { 'fleet:k1': { state: 'running' as const, step: 500, total: 1000, loss: 0.1, eta: 600, stage: null, instance: 4242, label: 'big', connection: 'unreachable' as const, capability: 'full' as const, stale_since: 900 } } }
  it('lays the fleet topic over a running row: progress, eta and connection', () => {
    const [it] = buildItems([fleetRow()], null, null, topic)
    expect([it.step, it.total, it.live?.etaSeconds, it.remote?.connection]).toEqual([500, 1000, 600, 'unreachable'])
    expect(overlayFleet([fleetRow({ state: 'finished' })], topic)[0].row.step).toBeNull()
  })
  it('says the instance and connection under the name, and can be ticked (Remove forgets it; since 4.149.0)', () => {
    const [it] = buildItems([fleetRow()], null, null, topic)
    const line = subLine(it, 1000)[0]
    expect(line).toMatchObject({ icon: 'error', tone: 'err' })
    expect(line.text).toContain('Instance 4242 (big): Unreachable, last seen 2 min ago')
    expect(tickable([it])).toEqual([it])
  })
  it('a vast.ai run whose instance is gone is not running any more for Remove, whatever its record says', () => {
    const [going] = buildItems([fleetRow({ state: 'running' })], null, null, topic)
    expect(removeItem(going)).toMatchObject({ id: going.id, fleet: fleetKey(going.id) })
    const gone = { ...going, remote: { ...going.remote!, connection: 'instance_gone' as const } }
    expect(staysRunning(gone)).toBe(false)
    expect(removeItem(gone).running).toBe(false)
    expect(staysRunning({ ...going, remote: { ...going.remote!, connection: 'live' as const } })).toBe(true)
  })
})
