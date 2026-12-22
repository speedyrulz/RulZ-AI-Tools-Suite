// A rented machine must never keep running without the app saying so: the rental records through the service, a crash at
// every point, quitting in each stage, the check with every kind of answer, the page's buttons, and a search for the
// keys in everything the tests wrote. Fakes only (quant-vast-fakes.ts): nothing is started, nobody is asked.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { QuantOpenRental, QuantRentals } from '@shared/quant'
import {
  asks,
  called,
  destroyed,
  ended,
  everything,
  HF_KEY,
  last,
  OFFER,
  records,
  rented,
  reportObj,
  setupVast,
  startRun,
  tick,
  until,
  VAST_KEY,
  vreq,
  type RentalRequest,
  type Run,
  type VastFake,
  type VastOptions
} from './quant-vast-fakes'

vi.setConfig({ testTimeout: 30_000 })

const CONSOLE = 'https://cloud.vast.ai/instances/'
const made: VastFake[] = []
function setup(opts: VastOptions = {}): VastFake {
  const f = setupVast(opts)
  made.push(f)
  return f
}
afterEach(async () => {
  for (const f of made.splice(0)) {
    for (const r of f.rentals) r.close(1)
    await f.svc.dispose()
    f.tree.cleanup()
  }
})
const open = async (f: VastFake): Promise<QuantOpenRental[]> => (await f.svc.rentals()).open
/** The same folders and answers for a new service, with the record as if the machine had never been seen alive. */
function seenByNobody(f: VastFake): VastFake['svc'] {
  const [e] = records(f)
  writeFileSync(win32.join(f.rentalsDir, `${e.id}.json`), JSON.stringify({ ...e, state: 'open', closedAt: null, seenAlive: null }))
  const g = setup({ on: f })
  g.keys = f.keys
  ;(g.svc as unknown as { d: { keys: unknown } }).d.keys = (f.svc as unknown as { d: { keys: unknown } }).d.keys
  g.svc.on('measureJob', (j) => f.mjobs.push(j))
  return g.svc
}
/** A run that ended while its machine stayed. */
async function leftRunning(f: VastFake, id = 555): Promise<Run> {
  const r = await startRun(f)
  await rented(f, r, id)
  r.p.close(2)
  await ended(f)
  return r
}

describe('the record of a rental', () => {
  it('is on the disk before the engine starts, with the exact label the engine gets, the account and the caps', async () => {
    const f = setup()
    f.clock = 777
    const r = await startRun(f)
    expect(r.p.atStart.records).toEqual([
      { version: 1, id: r.id, label: r.p.atStart.job.vast.label, startedAt: 777, runDir: r.runDir, name: 'x.safetensors', capUsd: 3, maxHours: 2, offer: null, account: '42', instances: [], state: 'open', closedAt: null, seenAlive: null }
    ])
    expect(await open(f)).toMatchObject([{ id: r.id, state: 'running', canDestroy: false, canDismiss: false }])
  })

  it('that cannot be written refuses the start: nothing is started, no run folder stays, and the next start works', async () => {
    let full = true
    const f = setup({
      over: {
        writeRental: async (path, text) => {
          if (full) throw new Error('ENOSPC: no space left on device')
          const { writeFlushed } = await import('../src/main/quant/rentals')
          await writeFlushed(path, text)
        }
      }
    })
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(/record of this rental could not be written.*nothing was rented/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toEqual([])
    expect(f.svc.isBusy()).toBe(false)
    expect(f.awake).toEqual([])
    expect(() => readFileSync(win32.join(f.tree.base, 'quant', 'q-vast-2', 'job.json'))).toThrow(/ENOENT/)
    full = false
    const r = await startRun(f)
    expect(r.p.atStart.records).toHaveLength(1)
  })

  it('a start is also refused without a folder for the records, or without the script that looks machines up', async () => {
    const f = setup({ over: { rentalsDir: undefined } })
    await expect(f.svc.startMeasure(vreq(f))).rejects.toThrow(/records of rented machines are not available/)
    const g = setup({ over: { hasRentalCheck: async () => false } })
    await expect(g.svc.startMeasure(vreq(g))).rejects.toThrow(/rental_check\.py is missing/)
    expect([...f.rentals, ...g.rentals]).toHaveLength(0)
  })

  it('learns the offer and the machine number while the run goes, and says when it cannot save them', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    await until(() => records(f)[0].instances.length === 1, 'the number on the disk')
    expect(records(f)[0]).toMatchObject({ offer: { gpuName: 'RTX 5090', dph: 0.62 }, instances: [555], state: 'open' })

    let fail = false
    const g = setup({
      over: {
        writeRental: async () => {
          if (fail) throw new Error('EIO')
        }
      }
    })
    const q = await startRun(g)
    fail = true
    await rented(g, q)
    await until(() => g.svc.log(q.id).includes('could not be saved'), 'the log line')
    expect((await g.svc.rentals()).problems.join(' ')).toMatch(/could not be saved/)
    expect(await open(g)).toMatchObject([{ machines: [{ id: 555 }] }])
  })

  it('is closed when vast.ai shows that the machine is gone, or when it is certain that nothing was asked for', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    expect(records(f)).toMatchObject([{ id: r.id, state: 'gone', instances: [555] }])
    expect(await open(f)).toEqual([])
    expect(await f.svc.checkRental(r.id)).toMatchObject({ destroyed: true, instances: [] })
  })

  // Old: judged by the offer line and by the wording of the engine's refusals. Now by mqo_run.py's marks on stderr.
  it.each<[string, (r: Run) => void, boolean]>([
    ['no offer', (r) => (r.p.err('mqo: error: No matching Vast offer\n'), r.p.close(2)), true],
    ['a crash of the engine before its request', (r) => (r.p.err('Traceback (most recent call last):\n  boom\n'), r.p.close(1)), true],
    ['the launcher refused the engine', (r) => (r.p.err('mqo_run: engine vast changed, refusing to run\n'), r.p.close(88)), true],
    ['a stop before the offer', (r) => r.p.close(130), true],
    ['a stop in the first instants of Python (0xC000013A)', (r) => r.p.close(3221225786), true],
    ['the host refused to start it', (r) => r.p.failStart('Windows did not let the process that looks after the rental leave the app'), true],
    ['an offer, then a check of the engine that failed (any wording)', (r) => (r.p.out(OFFER), r.p.err('mqo: error: Hugging Face bucket lookup failed\n'), r.p.close(2)), true],
    ['an offer, then a stop', (r) => (r.p.out(OFFER), r.p.close(130)), true],
    ['vast.ai refused the request', (r) => (asks(r.p), r.p.err('RULZ_RENT_REFUSED\nmqo: error: Vast refused the rental request\n'), r.p.close(2)), true],
    ['refused, and the run vanished after that', (r) => (asks(r.p), r.p.err('RULZ_RENT_REFUSED\n'), r.p.close(1)), true],
    ['a part of its output was left out', (r) => (r.p.out('[winhost: 5000 bytes of output were left out here]\n'), r.p.close(130)), false],
    ['it vanished without a word', (r) => r.p.close(1), false],
    ['it vanished after the offer', (r) => (r.p.out(OFFER), r.p.close(1)), false],
    ['asked, and the engine only says that it was refused', (r) => (asks(r.p), r.p.err('mqo: error: Vast refused the rental request\n'), r.p.close(2)), false],
    ['asked, then stopped', (r) => (asks(r.p), r.p.close(130)), false],
    ['refused, the request mark after an unfinished line', (r) => (r.p.out(OFFER), r.p.err('loading 40%RULZ_RENT_ASKED\nRULZ_RENT_REFUSED\n'), r.p.close(2)), true],
    // It closes the record, so other text in front of it makes it no mark (it could be anybody's words).
    ['refused, but behind other text', (r) => (asks(r.p), r.p.err('retry RULZ_RENT_REFUSED\n'), r.p.close(2)), false],
    ['asked, the mark after an unfinished line', (r) => (r.p.err('loading 40%RULZ_RENT_ASKED\n'), r.p.close(130)), false],
    ['an answer without a request before it is none', (r) => (r.p.err('RULZ_RENT_REFUSED\nRULZ_RENT_ID 5\n'), r.p.close(1)), false],
    ['marks on stdout do not count', (r) => (asks(r.p), r.p.out('RULZ_RENT_REFUSED\n'), r.p.close(2)), false],
    ['an unclear request', (r) => (asks(r.p), r.p.out(`Vast create response unclear; looking for instance labelled ${r.label}\n`), r.p.close(2)), false]
  ])('a run without a machine number: %s', async (_name, play, certain) => {
    const f = setup()
    const r = await startRun(f)
    play(r)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(certain ? null : false)
    expect(records(f)[0].state).toBe(certain ? 'gone' : 'open')
    expect(called(f, 'rental-check')).toHaveLength(certain ? 0 : 1)
    if (certain) {
      expect(last(f).error ?? '').not.toMatch(/not confirmed destroyed/i)
      expect(await f.svc.checkRental(r.id)).toMatchObject({ destroyed: null, message: 'Nothing was rented for this run.' })
    } else {
      expect(last(f).error).toContain(CONSOLE)
      expect(await open(f)).toMatchObject([{ id: r.id, state: 'unknown', canDismiss: true }])
    }
  })

  it('a number without a request before it is not taken, and text in front of a mark still reaches the log', async () => {
    const f = setup()
    const r = await startRun(f)
    r.p.err('RULZ_RENT_ID 999\nloading 40%RULZ_RENT_ASKED\nx RULZ_RENT_ID 555\n')
    await until(() => records(f)[0].instances.length === 1, 'the number')
    expect(records(f)[0].instances).toEqual([555])
    expect(f.svc.log(r.id)).toContain('loading 40%')
    expect(f.svc.log(r.id)).not.toContain('RULZ_RENT_')
  })

  it('the number of the mark is on the disk before the engine says it, and no mark reaches the log', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    r.p.err('RULZ_RENT_ID 555\r\n')
    await until(() => records(f)[0].instances.length === 1, 'the number')
    expect(records(f)[0].instances).toEqual([555])
    expect(last(f).rental?.instanceId).toBeNull() // the engine's own line has not come
    r.p.close(1) // and never does: the run vanished
    await ended(f)
    expect((called(f, 'rental-check')[0].files.request as RentalRequest).entries[0].instances).toEqual([555])
    expect(records(f)[0].state).toBe('gone')
    expect(last(f).rental).toMatchObject({ instanceId: 555, destroyed: true })
    expect(everything(f)).not.toContain('RULZ_RENT_')
  })

  it('machine numbers the engine found by the label count, and are looked up', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    r.p.out(`Interrupted while renting; looking for instance labelled ${r.label} to destroy it\nDestroyed instance 901 (${r.label})\n`)
    r.p.close(130)
    await ended(f)
    expect((called(f, 'rental-check')[0].files.request as RentalRequest).entries[0].instances).toEqual([901])
    expect(records(f)[0]).toMatchObject({ state: 'gone', instances: [901] })
    const g = setup()
    const q = await startRun(g)
    asks(q.p)
    q.p.err(`mqo: error: Vast create response was unclear; destroyed instance(s) [902, 903] labelled ${q.label}\n`)
    q.p.close(2)
    await ended(g)
    expect(records(g)[0]).toMatchObject({ state: 'gone', instances: [902, 903] })
  })

  it('text of the rented machine cannot change which machine is watched', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    r.p.out(`Vast instance 999 created (${r.label})\nDestroyed instance 998 (${r.label})\n${OFFER.replace('77', '78')}`)
    await tick(20)
    expect(last(f).rental).toMatchObject({ instanceId: 555, offer: { offerId: '77' } })
    destroyed(f, r, 0)
    await ended(f)
    expect(records(f)[0].instances).toEqual([555])
  })
})

describe('a crash of the app: another start on the same folders', () => {
  const after: Array<[string, (f: VastFake, r: Run) => Promise<void> | void, number[]]> = [
    ['right after the record was written', () => undefined, []],
    ['after the offer', async (f, r) => {
      asks(r.p)
      await until(() => records(f)[0].offer !== null, 'offer')
    }, []],
    ['after the machine was created', async (f, r) => {
      await rented(f, r)
      await until(() => records(f)[0].instances.length === 1, 'number')
    }, [555]],
    ['while it runs', async (f, r) => {
      await rented(f, r)
      r.p.out('running\n[mqo] measured 3/10 layers\n')
      await until(() => last(f).stage === 'measure' && records(f)[0].instances.length === 1, 'measure')
    }, [555]],
    ['while it is being stopped', async (f, r) => {
      await rented(f, r)
      f.svc.cancelMeasure(r.id)
      await until(() => r.p.stops === 1 && records(f)[0].instances.length === 1, 'stop')
    }, [555]]
  ]

  it.each(after)('%s: a machine that is there is found by its label and named', async (_name, play) => {
    const f = setup()
    const r = await startRun(f)
    await play(f, r)
    if (!f.vast.machines.length) f.vast.machines.push({ id: 555, label: r.label }) // the engine got that far
    const g = setup({ on: f }) // the old service just stops being used
    expect(await open(g)).toMatchObject([{ id: r.id, state: 'unchecked', canDestroy: false, canDismiss: false }])
    await g.svc.checkOpenRentals()
    const [o] = await open(g)
    expect(o).toMatchObject({ id: r.id, label: r.label, state: 'alive', machines: [{ id: 555, dph: 0.6 }], canDestroy: true, canDismiss: false })
    expect(o.text).toMatch(/still lists instance 555.*costs money/)
    expect(g.awake).toEqual([]) // an old open record keeps nobody awake
    expect(g.rentals).toHaveLength(0) // looked up only: nothing is destroyed by itself
    expect(called(g, 'rental-destroy')).toHaveLength(0)
  })

  it.each(after)('%s: a machine that the engine destroyed meanwhile', async (_name, play, known) => {
    const f = setup()
    const r = await startRun(f)
    await play(f, r)
    f.vast.machines = []
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    // Gone only with a number to look up; without one an empty list proves nothing.
    if (known.length) {
      expect(await open(g)).toEqual([])
    } else {
      expect(await open(g)).toMatchObject([{ id: r.id, state: 'unknown' }])
      // what the engine wrote about its end gives the number after all
      writeFileSync(win32.join(r.runDir, 'remote_run.json'), JSON.stringify({ label: r.label, instance_id: 700, cost_usd: 0.1 }))
      await g.svc.checkRentals()
      expect(await open(g)).toEqual([])
    }
  })

  it('remote_run.json of another label is not believed', async () => {
    const f = setup()
    const r = await startRun(f)
    writeFileSync(win32.join(r.runDir, 'remote_run.json'), JSON.stringify({ label: 'mqo-rmm-other-1', instance_id: 700 }))
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    expect(await open(g)).toMatchObject([{ state: 'unknown', machines: [] }])
  })

  it('a lost run folder does not lose the machine', async () => {
    const f = setup()
    const r = await leftRunning(f)
    const { rmSync } = await import('node:fs')
    rmSync(r.runDir, { recursive: true, force: true })
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    expect(await open(g)).toMatchObject([{ id: r.id, state: 'alive', machines: [{ id: 555 }] }])
  })
})

describe('quitting', () => {
  it('while the start is still being checked: nothing is started and nothing stays open', async () => {
    const f = setup()
    const starting = f.svc.startMeasure(vreq(f)).catch((e: Error) => e)
    await f.svc.dispose()
    expect(await starting).toBeInstanceOf(Error)
    expect(f.rentals).toHaveLength(0)
    expect(records(f).filter((e) => e.state === 'open')).toEqual([])
  })

  it('while the record is being written: the engine is not started, and the record is closed', async () => {
    let written: () => void = () => undefined
    const gate = new Promise<void>((res) => (written = res))
    let writing = false
    const f = setup({
      over: {
        writeRental: async (path, text) => {
          if (!writing) {
            writing = true
            await gate
          }
          const { writeFlushed } = await import('../src/main/quant/rentals')
          await writeFlushed(path, text)
        }
      }
    })
    const starting = f.svc.startMeasure(vreq(f)).catch((e: Error) => e)
    await until(() => writing, 'the record')
    await f.svc.dispose()
    written()
    expect(((await starting) as Error).message).toMatch(/closing/)
    expect(f.rentals).toHaveLength(0)
    expect(records(f)).toMatchObject([{ state: 'gone' }])
  })

  const stages: Array<[string, (f: VastFake, r: Run) => Promise<void> | void]> = [
    ['before the offer', () => undefined],
    ['while loading', async (f, r) => {
      await rented(f, r)
    }],
    ['while running', async (f, r) => {
      await rented(f, r)
      r.p.out('running\n[mqo] measured 3/10 layers\n')
      await until(() => last(f).stage === 'measure', 'measure')
    }],
    ['while fetching the results', async (f, r) => {
      await rented(f, r)
      r.p.out('running\ncomplete\n')
      await until(() => last(f).stage === 'fetch', 'fetch')
    }]
  ]
  it.each(stages)('%s: one stop, the engine cleans up, and the machine is looked up before the app goes', async (name, play) => {
    const f = setup()
    const r = await startRun(f)
    await play(f, r)
    const disposing = f.svc.dispose()
    await until(() => r.p.stops === 1, 'stop')
    setTimeout(() => destroyed(f, r, 130), 20)
    await disposing
    expect([r.p.stops, r.p.letGos]).toEqual([1, 0])
    expect(last(f).status).toBe('cancelled')
    expect(records(f)[0].state).toBe('gone')
    expect(called(f, 'rental-check')).toHaveLength(name === 'before the offer' ? 0 : 1)
  })

  it('while the rental request is out: waits for its answer, then stops', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    await until(() => last(f).rental?.offer !== null, 'offer')
    const disposing = f.svc.dispose()
    await tick(20)
    expect(r.p.stops).toBe(0)
    r.p.out(`Vast instance 555 created (${r.label})\n`)
    await until(() => r.p.stops === 1, 'stop')
    destroyed(f, r, 130)
    await disposing
    expect(records(f)[0]).toMatchObject({ state: 'gone', instances: [555] })
  })

  it('a stop that cannot be delivered: the app lets go at once (the host goes on trying) and still waits for the end', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    r.p.onStop = 'lost'
    const disposing = f.svc.dispose()
    await until(() => r.p.letGos === 1, 'let go')
    setTimeout(() => destroyed(f, r, 130), 20)
    await disposing
    expect(records(f)[0].state).toBe('gone')
  })

  it('a host that never answers holds the app only until the bound, and the next start names the machine', async () => {
    const f = setup({ over: { disposeWaitMs: 80 } })
    const r = await startRun(f)
    await rented(f, r)
    r.p.onStop = 'hold'
    f.svc.cancelMeasure(r.id) // its answer is out when the app quits
    await until(() => r.p.stops === 1, 'stop')
    const t = Date.now()
    await f.svc.dispose()
    expect(Date.now() - t).toBeLessThan(1500)
    expect(r.p.letGos).toBe(1)
    expect(last(f).error).toMatch(/the app closed while the engine was still stopping the rental/)
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    expect(await open(g)).toMatchObject([{ id: r.id, state: 'alive' }])
  })

  it('while only the check after the run is going: the message says that, not that the engine was still stopping', async () => {
    const f = setup({ over: { disposeWaitMs: 80 } })
    const r = await startRun(f)
    await rented(f, r)
    let go: () => void = () => undefined
    f.vast.hold = new Promise((res) => (go = res))
    destroyed(f, r, 0)
    await until(() => called(f, 'rental-check').length === 1, 'the check')
    await f.svc.dispose()
    expect(last(f).error).toMatch(/not confirmed destroyed: the run had ended, and the app closed while it was still asking vast\.ai/i)
    expect(last(f).error).not.toMatch(/still stopping/)
    f.vast.hold = null
    go()
    await tick(20)
  })

  it('a destroy on the user’s click is let finish', async () => {
    const f = setup()
    const r = await leftRunning(f)
    let answer: () => void = () => undefined
    const gate = new Promise<void>((res) => (answer = res))
    const start = (f.svc as unknown as { d: { start: (s: unknown) => { exit: (c: number) => void; say: (t: string) => void } } }).d
    const real = start.start
    start.start = (s) => {
      const h = real(s)
      const exit = h.exit.bind(h)
      h.exit = (c) => void gate.then(() => exit(c))
      return h
    }
    const destroying = f.svc.destroyRental(r.id, 555)
    await until(() => called(f, 'rental-destroy').length === 1, 'destroy')
    const disposing = f.svc.dispose()
    await tick(30)
    const h = called(f, 'rental-destroy')
    expect(h).toHaveLength(1)
    answer()
    await disposing
    expect((await destroying).ok).toBe(true)
    expect(f.vast.machines).toEqual([])
  })
})

describe('the check, with every kind of answer', () => {
  it.each<[string, (f: VastFake) => void, QuantOpenRental['state'] | 'gone', RegExp | null]>([
    ['gone', (f) => (f.vast.machines = []), 'gone', null],
    ['still listed', () => undefined, 'alive', /still lists instance 555/],
    ['another machine with its label', (f) => (f.vast.machines[0].id = 556), 'alive', /still lists instance 556/],
    ['an error with nothing listed', (f) => Object.assign(f.vast, { machines: [], complete: false, error: 'vast.ai answered with an error (HTTP 500)' }), 'unknown', /could not be asked/],
    ['a part of the list', (f) => Object.assign(f.vast, { machines: [], complete: false }), 'unknown', /did not send the whole list/],
    ['the machine could not be looked up', (f) => Object.assign(f.vast, { machines: [], unknown: [555] }), 'unknown', /what became of/],
    ['a key of another account', (f) => Object.assign(f.vast, { machines: [], account: 43 }), 'unknown', /belongs to another account/],
    ['the account was not told', (f) => Object.assign(f.vast, { machines: [], account: null, error: 'vast.ai did not say which account the API key belongs to' }), 'unknown', /not known whether the vast\.ai key/],
    ['no answer line', (f) => (f.vast.raw = { code: 0, stdout: 'Traceback\n' }), 'unknown', /could not be asked/],
    ['a crash of the script', (f) => (f.vast.raw = { code: 1, stdout: '' }), 'unknown', /could not be asked/],
    ['no key', (f) => (f.keys = {}), 'unknown', /could not be asked/]
  ])('%s', async (_name, change, want, text) => {
    const f = setup()
    const r = await leftRunning(f)
    if (want === 'unknown') {
      // Old: a machine that was just seen alive became "unknown" with such an answer. It stays alive now (its own test
      // below), so what each doubt says is looked at with a rental that was never seen alive.
      f.vast.machines = []
      f.vast.unknown = [555]
      f.svc = seenByNobody(f)
    }
    change(f)
    const view = await f.svc.checkRentals()
    if (want === 'gone') {
      expect(view.open).toEqual([])
      expect(records(f)[0].state).toBe('gone')
      return
    }
    expect(records(f)[0].state).toBe('open')
    expect(view.open).toMatchObject([{ id: r.id, state: want, canDestroy: want === 'alive', canDismiss: want === 'unknown' }])
    expect(view.open[0].text).toMatch(text!)
    expect(view.open[0].text).toContain(CONSOLE)
    expect(last(f).rental?.destroyed).toBe(false)
  })

  it.each<[string, (f: VastFake) => void]>([
    ['no answer', (f) => (f.vast.raw = { code: 1, stdout: '' })],
    ['an error', (f) => Object.assign(f.vast, { machines: [], complete: false, error: 'HTTP 500' })],
    ['a part of the list', (f) => Object.assign(f.vast, { machines: [], complete: false })],
    ['a key of another account', (f) => Object.assign(f.vast, { machines: [], account: 43 })],
    ['no key', (f) => (f.keys = {})]
  ])('a machine seen alive stays alive with %s: the number, the time, Destroy it now, and no dismissing, also over a restart', async (_name, change) => {
    const f = setup()
    f.clock = new Date(2026, 11, 21, 20, 15).getTime()
    const r = await leftRunning(f)
    f.clock += 3_600_000
    change(f)
    const look = async (x: VastFake): Promise<void> => {
      const [o] = (await x.svc.checkRentals()).open
      expect(o).toMatchObject({ id: r.id, state: 'alive', machines: [{ id: 555, status: 'running', dph: 0.6 }], canDestroy: true, canDismiss: false })
      expect(o.text).toMatch(/still listed instance 555.*2026-12-21 20:15.*could not be asked about it just now/)
      await expect(x.svc.dismissRental(r.id)).rejects.toThrow(/Destroy it first/)
    }
    await look(f)
    expect(last(f).rental?.destroyed).toBe(false)
    expect(last(f).error).toMatch(/still listed instance 555/)
    const g = setup({ on: f })
    g.keys = f.keys
    const [before] = await open(g)
    expect(before).toMatchObject({ state: 'alive', canDestroy: true, checkedAt: null })
    expect(before.text).toMatch(/has not been asked again in this session yet/)
    await look(g)
    // the opposite ends it
    Object.assign(f.vast, { machines: [], account: 42, complete: true, error: null, raw: null })
    g.keys = { VAST_API_KEY: VAST_KEY }
    expect((await g.svc.checkRentals()).open).toEqual([])
    expect(records(f)[0]).toMatchObject({ state: 'gone', seenAlive: null })
  })

  it('right after the run the key of the run asks, so a missing account number does not matter', async () => {
    const f = setup()
    f.httpAnswer = ((old) => (m: string, url: string) => (url.endsWith('users/current/') ? { status: 403, text: 'no' } : old(m, url)))(f.httpAnswer)
    const r = await startRun(f)
    expect(records(f)[0].account).toBeNull()
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    expect(records(f)[0]).toMatchObject({ state: 'gone', account: '42' })
  })

  it('a running rental is left out of the verdict, and its machine is not a stranger', async () => {
    const f = setup()
    const first = await leftRunning(f, 555)
    const r = await startRun(f)
    await rented(f, r, 556)
    const view = await f.svc.checkRentals()
    expect(view.open.map((o) => [o.id, o.state])).toEqual(expect.arrayContaining([[first.id, 'alive'], [r.id, 'running']]))
    expect(view.strangers).toEqual([])
    expect((called(f, 'rental-check').pop()!.files.request as RentalRequest).entries.find((e) => e.id === r.id)!.instances).toEqual([])
    await expect(f.svc.checkRental(r.id)).rejects.toThrow(/still running/)
  })

  it('machines of another copy of the app are named as strangers, never as lost ones and never destroyed', async () => {
    const f = setup()
    const other = setup() // another userData folder, the same account
    other.vast = f.vast
    const theirs = await startRun(other)
    f.vast.machines.push({ id: 900, label: theirs.label }, { id: 901, label: 'my-own-machine' })
    const r = await leftRunning(f)
    const view = await f.svc.rentals()
    expect(view.strangers).toEqual([{ id: 900, label: theirs.label, status: 'running', dph: 0.6 }])
    expect(view.open.map((o) => o.id)).toEqual([r.id])
    await expect(f.svc.destroyRental(r.id, 900)).rejects.toThrow(/not in the record/)
    await expect(f.svc.destroyRental(theirs.id === r.id ? 'q-none' : theirs.id, 900)).rejects.toThrow(/not open any more/)
    expect(called(f, 'rental-destroy')).toHaveLength(0)
  })

  it('a machine of a closed rental that turns up again opens it again', async () => {
    const f = setup()
    const a = await startRun(f)
    await rented(f, a)
    destroyed(f, a, 0)
    await ended(f)
    expect(records(f).find((e) => e.id === a.id)!.state).toBe('gone')
    await leftRunning(f, 700)
    f.vast.machines.push({ id: 556, label: a.label })
    const view = await f.svc.checkRentals()
    expect(view.open.find((o) => o.id === a.id)).toMatchObject({ state: 'alive', machines: [{ id: 556 }] })
    expect(records(f).find((e) => e.id === a.id)).toMatchObject({ state: 'open', instances: [555, 556] })
  })

  it('waking up checks again, two wake-ups at once share one check, and the page hears about it', async () => {
    const f = setup()
    const r = await leftRunning(f)
    f.vast.machines = []
    const n = called(f, 'rental-check').length
    f.views.length = 0
    await Promise.all([f.svc.checkOpenRentals(), f.svc.checkOpenRentals()])
    expect(called(f, 'rental-check')).toHaveLength(n + 1)
    expect(f.views.some((v) => v.checking)).toBe(true)
    expect(f.views[f.views.length - 1]).toMatchObject({ open: [], checking: false })
    expect(last(f)).toMatchObject({ id: r.id, rental: { destroyed: true } })
  })
})

describe('after a run whose machine is not known to be gone', () => {
  it('looks again with growing pauses, with the key of the run, until the machine is gone', async () => {
    const f = setup({ over: { rentalRetryMs: [5, 10, 20, 40] } })
    const r = await startRun(f)
    await rented(f, r)
    Object.assign(f.vast, { complete: false, error: 'vast.ai could not be reached' })
    r.p.close(2)
    await ended(f)
    expect(last(f).rental?.destroyed).toBe(false)
    f.keys = { VAST_API_KEY: 'another-key-0123456789' } // changed in Settings meanwhile
    await until(() => called(f, 'rental-check').length >= 2, 'a second look')
    expect(await open(f)).toMatchObject([{ id: r.id }]) // in view all the time
    Object.assign(f.vast, { machines: [], complete: true, error: null })
    await until(() => records(f)[0].state === 'gone' && last(f).rental?.destroyed === true, 'gone')
    expect(last(f).error).not.toMatch(/not confirmed destroyed/i)
    for (const c of called(f, 'rental-check')) expect(c.spec.env?.VAST_API_KEY).toBe(VAST_KEY)
    const n = called(f, 'rental-check').length
    await tick(120)
    expect(called(f, 'rental-check')).toHaveLength(n) // nothing left to ask
  })

  it('a machine of an unclear request that turns up late is found', async () => {
    const f = setup({ over: { rentalRetryMs: [10, 10, 10] } })
    const r = await startRun(f)
    asks(r.p)
    r.p.close(1)
    await ended(f)
    expect(await open(f)).toMatchObject([{ state: 'unknown' }])
    f.vast.machines.push({ id: 812, label: r.label })
    await until(() => records(f)[0].instances.includes(812), 'found')
    expect(await open(f)).toMatchObject([{ state: 'alive', machines: [{ id: 812 }], canDestroy: true }])
  })

  it('stays open and in view when no look settles it, and a quit does not wait for the pauses', async () => {
    const f = setup({ over: { rentalRetryMs: [1, 1] } })
    const r = await startRun(f)
    await rented(f, r)
    Object.assign(f.vast, { machines: [], complete: false, error: 'HTTP 500' })
    r.p.close(2)
    await until(() => called(f, 'rental-check').length === 3, 'every look')
    await tick(60)
    expect(called(f, 'rental-check')).toHaveLength(3)
    expect(await open(f)).toMatchObject([{ id: r.id, state: 'unknown', canDismiss: true }])
    const g = setup({ on: f, over: { rentalRetryMs: [60_000] } })
    const checking = g.svc.checkOpenRentals()
    await until(() => called(g, 'rental-check').length === 1, 'the first look')
    await tick(50)
    const t = Date.now()
    await g.svc.dispose()
    await checking
    expect(Date.now() - t).toBeLessThan(5000)
  })
})

describe('the buttons of the page', () => {
  it('"Destroy it now" destroys one machine by number and label, then looks again', async () => {
    const f = setup()
    const r = await leftRunning(f)
    const res = await f.svc.destroyRental(r.id, 555)
    expect(res).toMatchObject({ ok: true, message: 'Instance 555 is destroyed.', rentals: { open: [] } })
    const call = called(f, 'rental-destroy')[0]
    expect(call.args).toEqual(['--destroy', '555', '--label', r.label])
    expect(call.spec.env).toMatchObject({ VAST_API_KEY: VAST_KEY, HF_TOKEN: '', CIVITAI_TOKEN: '' })
    expect(records(f)[0].state).toBe('gone')
    expect(last(f).rental?.destroyed).toBe(true)
    await expect(f.svc.destroyRental(r.id, 555)).rejects.toThrow(/not open any more/)
  })

  it('a machine that was gone already: the script cannot say so for certain, the look after it can', async () => {
    const f = setup()
    const r = await leftRunning(f)
    f.destroyOut = () => {
      f.vast.machines = []
      return { code: 0, stdout: 'RULZ_DESTROY {"ok": false, "error": "vast.ai has no instance 555 for this API key (it may be gone already); nothing was destroyed"}\n' }
    }
    expect(await f.svc.destroyRental(r.id, 555)).toMatchObject({ ok: true, rentals: { open: [] } })
    // the same answer with a key of another account proves nothing
    const g = setup()
    const q = await leftRunning(g)
    g.destroyOut = () => {
      Object.assign(g.vast, { machines: [], account: 43 })
      return { code: 0, stdout: 'RULZ_DESTROY {"ok": false, "error": "vast.ai has no instance 555 for this API key"}\n' }
    }
    expect(await g.svc.destroyRental(q.id, 555)).toMatchObject({ ok: false, rentals: { open: [{ state: 'alive', canDismiss: false }] } })
  })

  it('a destroy that vast.ai confirmed ends "alive" also when the look after it gets no answer', async () => {
    const f = setup()
    const r = await leftRunning(f)
    f.destroyOut = () => {
      Object.assign(f.vast, { machines: [], complete: false, error: 'HTTP 500' })
      return { code: 0, stdout: 'RULZ_DESTROY {"ok": true, "error": null}\n' }
    }
    const res = await f.svc.destroyRental(r.id, 555)
    expect(res.ok).toBe(true)
    expect(res.message).toMatch(/^Instance 555 is destroyed\./)
    expect(res.rentals.open).toMatchObject([{ state: 'unknown', canDestroy: false, canDismiss: true }])
    expect(records(f)[0]).toMatchObject({ state: 'open', seenAlive: null })
  })

  it('a destroy that is not confirmed says so, whatever the script claims', async () => {
    const f = setup()
    const r = await leftRunning(f)
    f.destroyOut = () => ({ code: 0, stdout: `RULZ_DESTROY {"ok": false, "error": "HTTP 500 ${VAST_KEY}"}\n` })
    const no = await f.svc.destroyRental(r.id, 555)
    expect(no.ok).toBe(false)
    expect(no.message).not.toContain(VAST_KEY)
    f.destroyOut = () => ({ code: 0, stdout: 'garbage\n' })
    expect((await f.svc.destroyRental(r.id, 555)).message).toMatch(/not confirmed destroyed.*Destroy it in the vast\.ai console now/)
    // "ok", but vast.ai still lists it
    f.destroyOut = () => ({ code: 0, stdout: 'RULZ_DESTROY {"ok": true, "error": null}\n' })
    const still = await f.svc.destroyRental(r.id, 555)
    expect(still.ok).toBe(false)
    expect(still.rentals.open).toMatchObject([{ state: 'alive', canDestroy: true }])
  })

  it('never while its own run is still going, and not twice at once', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    await expect(f.svc.destroyRental(r.id, 555)).rejects.toThrow(/still going/)
    await expect(f.svc.dismissRental(r.id)).rejects.toThrow(/still going/)
    r.p.close(2)
    await ended(f)
    const [a, b] = await Promise.allSettled([f.svc.destroyRental(r.id, 555), f.svc.destroyRental(r.id, 555)])
    expect([a.status, b.status]).toEqual(['fulfilled', 'rejected'])
    expect(called(f, 'rental-destroy')).toHaveLength(1)
  })

  it('"I checked the vast.ai console" closes an unknown rental for good, but not one that is listed or not checked', async () => {
    const f = setup()
    const r = await leftRunning(f)
    await expect(f.svc.dismissRental(r.id)).rejects.toThrow(/still lists/)
    // nobody saw it alive, as far as the next start knows
    Object.assign(f.vast, { machines: [], unknown: [555] })
    seenByNobody(f)
    const g = setup({ on: f })
    await expect(g.svc.dismissRental(r.id)).rejects.toThrow(/Check this rental first/)
    await g.svc.checkRentals()
    const cost = f.history.get(r.id)!.rental!
    g.clock = new Date(2026, 11, 21, 23, 30).getTime()
    expect((await g.svc.dismissRental(r.id)).open).toEqual([])
    // its measurement (here a stored one) is settled with it: History and the page hear of it
    const told = g.mjobs[g.mjobs.length - 1]
    expect(told).toMatchObject({ id: r.id, rental: { destroyed: null, instanceId: 555, label: r.label, spentUsd: cost.spentUsd } })
    expect(told.error).toMatch(/Rental closed by you: you checked the vast\.ai console yourself on 2026-12-21\.$/)
    expect(told.error).not.toMatch(/not confirmed destroyed/i)
    expect(told.error).toMatch(/^mqo/) // the run's own error stays
    expect(g.history.get(r.id)).toEqual(told)
    expect(records(f)[0].state).toBe('dismissed')
    // asked again it stays closed while nothing new is known ...
    expect(await g.svc.checkRental(r.id)).toMatchObject({ destroyed: null, instances: null })
    expect(g.mjobs[g.mjobs.length - 1].rental?.destroyed).toBeNull()
    expect(records(f)[0].state).toBe('dismissed')
    // ... and comes back when its machine is there after all
    f.vast.machines = [{ id: 555, label: r.label }]
    expect(await g.svc.checkRental(r.id)).toMatchObject({ destroyed: false, instances: [555] })
    expect(await open(g)).toMatchObject([{ id: r.id, state: 'alive' }])
    const back = g.mjobs[g.mjobs.length - 1]
    expect(back.rental?.destroyed).toBe(false)
    expect(back.error).toMatch(/not confirmed destroyed/i)
    expect(back.error).not.toMatch(/closed by you/)
  })

  it('dismissing a rental of this session settles its measurement in the list too', async () => {
    const f = setup()
    const r = await startRun(f)
    asks(r.p)
    f.svc.cancelMeasure(r.id)
    await until(() => r.p.stops === 1, 'stop')
    r.p.close(130)
    await ended(f)
    await f.svc.dismissRental(r.id)
    const job = f.svc.measureJobs().find((j) => j.id === r.id)!
    expect(job).toMatchObject({ status: 'cancelled', rental: { destroyed: null } })
    expect(job.error).toMatch(/^Rental closed by you:/)
    expect(last(f)).toEqual(job)
  })
})

describe('machines of closed and missing records', () => {
  it('at app start, with nothing open: a machine of a closed record opens it again, and strangers are named', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    f.vast.machines.push({ id: 556, label: r.label }, { id: 900, label: 'mqo-rmm-elsewhere-11223344' })
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    const view = await g.svc.rentals()
    expect(view.open).toMatchObject([{ id: r.id, state: 'alive', machines: [{ id: 556 }] }])
    expect(view.strangers).toMatchObject([{ id: 900 }])
    expect(records(f)).toMatchObject([{ state: 'open', instances: [555, 556] }])
  })

  it('a damaged record alone is reason enough to look, and strangers are named', async () => {
    const f = setup()
    mkdirSync(f.rentalsDir, { recursive: true })
    writeFileSync(win32.join(f.rentalsDir, 'q-broken.json'), '{')
    f.vast.machines.push({ id: 900, label: 'mqo-rmm-q-broken-11223344' })
    await f.svc.checkOpenRentals()
    expect(called(f, 'rental-check')).toHaveLength(1)
    expect((await f.svc.rentals()).strangers).toMatchObject([{ id: 900 }])
  })

  it('with nothing open, a look that gets no answer is no alarm', async () => {
    const f = setup()
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    f.vast.raw = { code: 1, stdout: '' }
    const g = setup({ on: f, over: { rentalRetryMs: [1, 1] } })
    await g.svc.checkOpenRentals()
    expect(called(g, 'rental-check')).toHaveLength(1)
    expect((await g.svc.rentals()).problems).toEqual([])
    // asked for by the user it is said
    expect((await g.svc.checkRentals()).problems.join(' ')).toMatch(/could not be checked fully/)
  })

  it('a record that is opened again and cannot be saved is a problem on the page, and is saved at the next check', async () => {
    let fail = false
    const f = setup({
      over: {
        writeRental: async (path, text) => {
          if (fail) throw new Error('EACCES')
          const { writeFlushed } = await import('../src/main/quant/rentals')
          await writeFlushed(path, text)
        }
      }
    })
    const r = await startRun(f)
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    f.vast.machines.push({ id: 556, label: r.label })
    fail = true
    const view = await f.svc.checkRentals() // the check itself works without the ledger
    expect(view.open).toMatchObject([{ id: r.id, state: 'alive', machines: [{ id: 556 }] }])
    expect(view.problems).toHaveLength(1)
    expect(view.problems[0]).toMatch(/machine of a rental that was closed is there again .*could not be opened again \(EACCES\)/)
    expect(view.problems[0]).toContain(r.label)
    expect(records(f)[0].state).toBe('gone')
    fail = false
    expect((await f.svc.checkRentals()).problems).toEqual([])
    expect(records(f)[0]).toMatchObject({ state: 'open', instances: [555, 556] })
  })

  it('the request of a check is written to the temp folder, not to the ledger, and is gone afterwards', async () => {
    const f = setup()
    await leftRunning(f)
    const file = called(f, 'rental-check')[0].args[1]
    const temp = win32.join(f.tree.dir, 'temp')
    expect(file.startsWith(temp)).toBe(true)
    expect(readdirSync(temp)).toEqual([])
    expect(readdirSync(f.rentalsDir)).toHaveLength(1)
  })

  it('after a dismissal: a look at once and later ones; a machine that turns up opens the rental again; Windows may sleep', async () => {
    const f = setup({ over: { dismissedRetryMs: [1000, 300] } })
    const r = await startRun(f)
    asks(r.p)
    r.p.close(1)
    await ended(f)
    await until(() => f.awake.length === 2, 'sleep')
    const n = called(f, 'rental-check').length
    await f.svc.dismissRental(r.id)
    await until(() => called(f, 'rental-check').length === n + 1, 'the look at once')
    // its answer must be in before the machine turns up, or this look finds it already
    while ((await f.svc.rentals()).checking) await tick(5)
    expect(await open(f)).toEqual([])
    f.vast.machines.push({ id: 812, label: r.label })
    await until(() => called(f, 'rental-check').length === n + 2, 'the second look')
    await until(() => records(f)[0].state === 'open', 'open again')
    expect(await open(f)).toMatchObject([{ state: 'alive', machines: [{ id: 812 }] }])
    await tick(700)
    expect(called(f, 'rental-check')).toHaveLength(n + 2) // it is open: the page has it now
    expect(f.awake).toEqual([true, false])
  })
})

describe('keeping Windows awake', () => {
  // Old: as long as any record was open.
  it('from before the engine starts until the machine is gone', async () => {
    const f = setup()
    const r = await startRun(f)
    expect(f.awake).toEqual([true])
    await rented(f, r)
    destroyed(f, r, 0)
    await ended(f)
    await until(() => f.awake.length === 2, 'sleep')
    expect(f.awake).toEqual([true, false])
  })

  it('during the looks after the run, and no longer: not for a machine that stays or a record that stays unknown', async () => {
    const f = setup({ over: { rentalRetryMs: [60, 60] } })
    const r = await startRun(f)
    await rented(f, r)
    r.p.close(2)
    await ended(f)
    await tick(20)
    expect(f.awake).toEqual([true]) // still looking
    await until(() => f.awake.length === 2, 'the last look')
    expect(called(f, 'rental-check')).toHaveLength(3)
    expect(f.awake).toEqual([true, false])
    expect(await open(f)).toMatchObject([{ state: 'alive' }])
    await f.svc.checkRentals()
    expect(f.awake).toEqual([true, false])
  })

  it('ends at once when the rental is closed between two looks, and when nothing was rented', async () => {
    const f = setup({ over: { rentalRetryMs: [60_000] } })
    const r = await startRun(f)
    await rented(f, r)
    r.p.close(2)
    await ended(f)
    await f.svc.destroyRental(r.id, 555)
    expect(f.awake).toEqual([true, false])
    const q = await startRun(f)
    q.p.close(130)
    await ended(f)
    await until(() => f.awake.length === 4, 'sleep')
    expect(f.awake).toEqual([true, false, true, false])
  })
})

describe('no key anywhere', () => {
  it('not in a file, an argument, the log, an error, a view, the history or a record, over a whole life with everything going wrong', async () => {
    const f = setup()
    await f.svc.vastDryRun(vreq(f))
    const r = await startRun(f, { build: { targets: [{ kind: 'all', format: 'nvfp4' }], upload: 'hf-bucket:me/bucket' } })
    await rented(f, r)
    r.p.out(`token ${HF_KEY}\n`)
    r.p.err(`Authorization: Bearer ${VAST_KEY}\nmqo: error: bad ${VAST_KEY}\n`)
    Object.assign(f.vast, { complete: false, error: `odd ${VAST_KEY}` })
    r.p.close(2)
    await ended(f)
    f.destroyOut = () => ({ code: 0, stdout: `RULZ_DESTROY {"ok": false, "error": "odd ${HF_KEY}"}\n` })
    const no = await f.svc.destroyRental(r.id, 555)
    f.destroyOut = null
    const g = setup({ on: f })
    await g.svc.checkOpenRentals()
    Object.assign(f.vast, { complete: true, error: null })
    const yes = await g.svc.destroyRental(r.id, 555)
    const q = await startRun(g)
    await rented(g, q, 600)
    writeFileSync(win32.join(q.runDir, 'report.json'), JSON.stringify(reportObj()))
    destroyed(g, q, 0)
    await ended(g)
    const views: QuantRentals[] = [no.rentals, yes.rentals, await g.svc.rentals()]
    const all = [everything(f), everything(g), JSON.stringify([no, yes, views]), ...f.svc.measureJobs().map((j) => f.svc.log(j.id))].join('\n')
    expect(all).toContain('[hidden]')
    for (const k of [VAST_KEY, HF_KEY, Buffer.from(VAST_KEY).toString('base64')]) expect(all.includes(k), 'a key was written').toBe(false)
    // and they did reach the engine the one way they may
    expect(r.p.spec.env).toMatchObject({ VAST_API_KEY: VAST_KEY, HF_TOKEN: HF_KEY })
  })
})
