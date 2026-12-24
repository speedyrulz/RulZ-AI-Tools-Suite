// Quantize on Windows is wired in: every quant:* request of the renderer reaches the service (none is refused in index.ts),
// the service gets the lpips folder and installer and what a rental needs, the queue runs a local quantize job and refuses
// a vast.ai one, and open rentals are checked at start-up and when Windows wakes up. index.ts needs Electron, so its wiring is read as source.
import { EventEmitter } from 'node:events'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QUANT_QUEUE_NO_RENTAL } from '@shared/quant'
import { QUEUE_KINDS, type QueueKind } from '@shared/queue'
import { buildAdapters, type AdapterServices } from '../src/main/queue/adapters'
import { BusyError } from '../src/main/queue/busy'
import { QueueService, type QueueHost, type QueueStoreLike } from '../src/main/queue/service'
import type { QueueLoad } from '../src/main/queue/store'
import { makeLoraEnv } from './lora-env'

const root = join(__dirname, '..')
const index = readFileSync(join(root, 'src', 'main', 'index.ts'), 'utf8').replace(/\r\n/g, '\n')
const ipc = readFileSync(join(root, 'src', 'shared', 'ipc.ts'), 'utf8').replace(/\r\n/g, '\n')

describe('IPC: every Quantize request reaches the service', () => {
  // The request map of ipc.ts comes before its events map; its quant:* lines have a function type.
  const requests = [...ipc.slice(0, ipc.indexOf('Events')).matchAll(/^\s*'(quant:[A-Za-z]+)': \(/gm)].map((m) => m[1])

  it('the list of requests is the one the renderer uses', () => {
    expect(requests).toEqual(
      expect.arrayContaining([
        'quant:start',
        'quant:startMeasure',
        'quant:buildMix',
        'quant:startVerify',
        'quant:installLpips',
        'quant:vastDryRun',
        'quant:cancel',
        'quant:probe',
        'quant:checkRental',
        'quant:rentals',
        'quant:checkRentals',
        'quant:destroyRental',
        'quant:dismissRental'
      ])
    )
    expect(requests.length).toBeGreaterThan(25)
  })

  it.each(requests)('%s has a handler that calls the quant service', (channel) => {
    const at = index.indexOf(`handle('${channel}'`)
    expect(at, `${channel} has no handler in index.ts`).toBeGreaterThan(-1)
    // up to the next handler (saveMixes is written over several lines)
    const next = index.slice(at + 1).search(/\n {2}(handle\(|ipcMain\.|\/\/)/)
    const line = index.slice(at, next < 0 ? undefined : at + 1 + next)
    expect(line).toMatch(/quant\.[A-Za-z]+\(/)
    expect(line).not.toMatch(/reject|Unavailable|quantOff/)
  })

  it('the start calls pass their request on to the service', () => {
    for (const [channel, call] of [
      ['quant:start', 'quant.start(recipe)'],
      ['quant:startMeasure', 'quant.startMeasure(req)'],
      ['quant:buildMix', 'quant.buildMix(req)'],
      ['quant:startVerify', 'quant.startVerify(req)'],
      ['quant:installLpips', 'quant.installLpips()'],
      ['quant:vastDryRun', 'quant.vastDryRun(req)'],
      ['quant:destroyRental', 'quant.destroyRental(rentalId, instanceId)'],
      ['quant:dismissRental', 'quant.dismissRental(rentalId)']
    ]) {
      expect(index).toContain(`handle('${channel}', `)
      expect(index.slice(index.indexOf(`handle('${channel}'`), index.indexOf('\n', index.indexOf(`handle('${channel}'`)))).toContain(call)
    }
  })
})

describe('index.ts: the switches and the service wiring', () => {
  it('has no Quantize gate left, and the queue adapters get no "unavailable" text', () => {
    expect(index).not.toContain('QUANTIZE_AVAILABLE')
    expect(index).not.toContain('QUANTIZE_UNAVAILABLE_MESSAGE')
    expect(index).not.toContain('quantUnavailable')
    expect(index).not.toContain('quantOff')
  })

  it('builds the quantizer with the lpips folder, the installer and the busy flag of the installer (lazy: lpips is built later)', () => {
    const at = index.indexOf('quant = new QuantService({')
    const block = index.slice(at, index.indexOf('\n  })\n', at))
    expect(block).toContain("lpipsDir: lpipsDirOf(app.getPath('userData'))")
    expect(block).toContain('installLpips: () => lpips.install()')
    expect(block).toContain('lpipsBusy: () => lpips.status().busy')
    expect(block).not.toContain('vastAvailable')
    expect(index.indexOf('lpips = new LpipsService(')).toBeGreaterThan(at)
  })

  it('the lpips installer is busy for scores and a Quantize verification only', () => {
    const at = index.indexOf('lpips = new LpipsService({')
    const block = index.slice(at, index.indexOf('\n  })\n', at))
    expect(block).toContain('isBusy: () => scores.isBusy() || quant.usesLpipsFolder()')
    expect(block).not.toContain('quant.isBusy()')
  })

  // Old: "the start-up check of rentals of earlier versions is behind its own switch, and the switch is off".
  it('rentals: the service gets its records and SSH key folders in the app data, and keeps Windows awake through Electron', () => {
    const at = index.indexOf('quant = new QuantService({')
    const block = index.slice(at, index.indexOf('\n  })\n', at))
    expect(block).toContain("rentalsDir: join(app.getPath('userData'), 'quant', 'rentals')")
    expect(block).toContain("sshKeys: new AppSshKeys(join(app.getPath('userData'), 'ssh'))")
    // The blocker itself is shared with the other long work (keepAwake.ts, tests/keep-awake.test.ts).
    expect(block).toContain("keepAwake: (on) => awake.set('rental', on)")
    expect(index).toContain("() => powerSaveBlocker.start('prevent-app-suspension')")
    expect(index).toContain('(id) => powerSaveBlocker.stop(id)')
    // The test hooks stay test hooks: the real process type is used.
    expect(block).not.toMatch(/startRental|hasRentalCheck|writeRental/)
  })

  it('open rentals are checked at start-up and when Windows wakes up, with no switch in front, and the page hears of changes', () => {
    expect(index).not.toContain('VAST_RENTALS')
    expect(index).toMatch(/\n  checkOpenRentals\(\)\n  powerMonitor\.on\('resume', checkOpenRentals\)\n/)
    expect(index).toContain("quant.on('rentals', (r: QuantRentals) => broadcast('quant:rentalsChanged', r))")
  })

  it('the quit waits for the quantizer, so a rental is stopped and looked up first', () => {
    expect(index.slice(index.indexOf("app.on('before-quit'"))).toMatch(/Promise\.all\(\[[^\]]*quant\.dispose\(\)[^\]]*\]\)/)
  })

  it('nothing of the app starts WSL any more', () => {
    const below = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? below(join(dir, e.name)) : [join(dir, e.name)]))
    expect(below(join(root, 'src', 'main')).filter((file) => /wsl\.exe|server\/wsl'|\/wslFiles'|\.rulz-model-merger/.test(readFileSync(file, 'utf8')))).toEqual([])
  })
})

// ---- the queue, with the real adapters and a fake quantizer ----

const env = makeLoraEnv()
class FakeStore implements QueueStoreLike {
  async load(): Promise<QueueLoad> {
    return { file: null, notice: null, locked: null }
  }
  async save(): Promise<void> {}
  async whenIdle(): Promise<void> {}
}

function rig(quant: Record<string, unknown>) {
  const services = {
    merge: Object.assign(new EventEmitter(), { jobs: () => [], isBusy: () => false }),
    lora: Object.assign(new EventEmitter(), { jobs: () => [] }),
    extract: Object.assign(new EventEmitter(), { jobs: () => [] }),
    combine: Object.assign(new EventEmitter(), { jobs: () => [] }),
    quant: Object.assign(new EventEmitter(), { jobs: () => [], cancel: () => undefined, inspect: async () => ({ problems: [] }) }, quant),
    grids: Object.assign(new EventEmitter(), {}),
    settings: env.settings,
    ownRecord: () => ({ baseDir: 'C:\\base' })
  }
  const adapters = buildAdapters(services as unknown as AdapterServices)
  const host: QueueHost = {
    busyWhat: () => null,
    target: async () => ({ ok: true, target: { mode: 'own' } }),
    place: () => ({ mode: 'own' }),
    wsl: () => ({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' }),
    freeOwnServer: async () => undefined
  }
  const q = new QueueService({ store: new FakeStore(), adapters, host, onState: () => undefined, pollMs: 50 })
  return { q, quantSvc: services.quant }
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

describe('the queue runs Quantize on this PC', () => {
  const recipe = { source: 'm.safetensors', format: 'int8_convrot', outputName: 'm_int8' }

  it('a queued quantize job is started through the service and ends with its job', async () => {
    const started: unknown[] = []
    const { q, quantSvc } = rig({
      start: async (r: unknown) => {
        started.push(r)
        return { id: 'qj1', status: 'running', error: null }
      }
    })
    await q.add({ kind: 'quantize', recipe } as never)
    q.start()
    await vi.advanceTimersByTimeAsync(10)
    expect(started).toEqual([recipe])
    expect(q.get().entries[0]).toMatchObject({ status: 'running', jobId: 'qj1' })
    quantSvc.emit('job', { id: 'qj1', status: 'done', error: null })
    await vi.advanceTimersByTimeAsync(10)
    expect(q.get().entries[0].status).toBe('done')
  })

  it('a mix build is started through the service as well', async () => {
    const built: unknown[] = []
    const { q } = rig({
      report: async () => ({ meta: { source: 'm.safetensors', reportSha256: 'x' }, mixes: [{ id: 'mx', settings: {} }] }),
      buildMix: async (r: unknown) => {
        built.push(r)
        return { id: 'qj2', status: 'running', error: null }
      }
    })
    await q.add({ kind: 'quantMix', recipe: { reportId: 'r', mixId: 'mx', outputName: 'mix_out' } } as never)
    q.start()
    await vi.advanceTimersByTimeAsync(10)
    expect(built).toEqual([{ reportId: 'r', mixId: 'mx', outputName: 'mix_out' }])
  })

  it('a quantizer that says it is busy makes the job wait, not fail', async () => {
    let calls = 0
    const { q } = rig({
      start: async () => {
        if (++calls === 1) throw new BusyError('A measurement is going.')
        return { id: 'qj3', status: 'running', error: null }
      }
    })
    await q.add({ kind: 'quantize', recipe } as never)
    q.start()
    await vi.advanceTimersByTimeAsync(10)
    expect(q.get().entries[0].status).toBe('checking')
    expect(q.get().entries[0].error).toBeNull()
    await vi.advanceTimersByTimeAsync(1500)
    expect(calls).toBe(2)
    expect(q.get().entries[0]).toMatchObject({ status: 'running', jobId: 'qj3' })
  })

  it('a job that asks for a vast.ai rental is refused with the plain text, and nothing is started', async () => {
    const start = vi.fn()
    const { q } = rig({ start, buildMix: start })
    await expect(q.add({ kind: 'quantize', recipe: { ...recipe, target: 'vast' } } as never)).rejects.toThrow(QUANT_QUEUE_NO_RENTAL)
    await expect(q.add({ kind: 'quantMix', recipe: { reportId: 'r', mixId: 'm', outputName: 'o', target: 'vast' } } as never)).rejects.toThrow('Measurements on a rented machine are not run from the queue. Start them on the Quantize page.')
    expect(q.get().entries).toHaveLength(0)
    expect(start).not.toHaveBeenCalled()
  })

  it('every queue kind still has an adapter', () => {
    const { q } = rig({})
    expect(q.get().entries).toEqual([])
    const kinds: QueueKind[] = [...QUEUE_KINDS]
    expect(kinds).toContain('quantize')
    expect(kinds).toContain('quantMix')
  })
})

describe('the Quantize page texts', () => {
  const base = join(root, 'src', 'renderer', 'src')
  const below = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? below(join(dir, e.name)) : [join(dir, e.name)]))
  const text = (f: string): string => readFileSync(f, 'utf8').replace(/\r\n/g, '\n')

  it('the rental switch is gone from the renderer, and no text of it says that rentals are unavailable', () => {
    for (const f of below(base).filter((x) => /\.(ts|tsx)$/.test(x))) {
      const src = text(f)
      expect(src, f).not.toMatch(/VAST_RENTALS_ON|VAST_OFF_TEXT|vastOffReason|QUANT_VAST_UNAVAILABLE/)
      expect(src, f).not.toMatch(/rentals are not available|not available on Windows|on Windows yet/i)
    }
    // the generic "disabled option" of the radio group stays (it is not part of the switch), but the Where card uses none
    expect(text(join(base, 'components', 'quant', 'VastCards.tsx'))).not.toMatch(/disabled: true|<fieldset disabled/)
  })

  it('the card of rented machines is on every tab of the page, above the sections, and the store is followed for the whole session', () => {
    const page = text(join(base, 'pages', 'QuantizePage.tsx'))
    expect(page).toContain("import { RentalsCard } from '../components/quant/RentalsCard'")
    const at = page.indexOf('<RentalsCard />')
    expect(at).toBeGreaterThan(page.indexOf('<PageTitle'))
    expect(at).toBeLessThan(page.indexOf('<Segmented label="Section"'))
    // not inside one section: it is written once, in the page itself
    expect(page.match(/<RentalsCard \/>/g)).toHaveLength(1)
    expect(text(join(base, 'App.tsx'))).toContain('useEffect(() => useRentals.getState().init(), [])')
    const store = text(join(base, 'stores', 'quantRentals.ts'))
    expect(store).toContain("invoke('quant:rentals')")
    expect(store).toContain("window.rulz.on('quant:rentalsChanged'")
    expect(store).not.toMatch(/setInterval|setTimeout|window\.setTimeout/)
  })

  it('the side bar badge reads the same store, and the console link opens like the other links', () => {
    const rail = text(join(base, 'components', 'shell', 'NavRail.tsx'))
    expect(rail).toContain('rentalsAliveCount(s.rentals)')
    expect(rail).toContain('rentalsUnsettledCount(s.rentals)')
    expect(rail).toContain('s.rentals?.problems.length')
    expect(rail).toContain("it.page === 'quantize'")
    const card = text(join(base, 'components', 'quant', 'RentalsCard.tsx'))
    expect(card).toContain('target="_blank" rel="noreferrer"')
    // the destroy and dismiss calls are made from the store only, and only after a dialog was confirmed
    expect(card).toMatch(/<DestroyDialog[\s\S]*onConfirm=\{\(\) => \{[\s\S]*onDestroy\(id\)/)
    expect(card).toMatch(/<DismissDialog[\s\S]*onConfirm=\{\(\) => \{[\s\S]*onDismiss\(\)/)
    expect(card).not.toMatch(/onClick=\{[^}]*onDestroy\(/)
    expect(card).not.toMatch(/onClick=\{[^}]*onDismiss\(/)
  })
  it('has no "not on Windows yet" notice, shows the one-time note, and no text a user reads says WSL', () => {
    const page = readFileSync(join(base, 'pages', 'QuantizePage.tsx'), 'utf8')
    expect(page).toContain('<EarlierRentalsNote />')
    expect(page).not.toMatch(/not (available|on|supported)[^'`"]*Windows/i)
    const files = [
      join(base, 'pages', 'QuantizePage.tsx'),
      join(base, 'components', 'settings', 'CloudKeysCard.tsx'),
      ...readdirSync(join(base, 'components', 'quant')).map((f) => join(base, 'components', 'quant', f))
    ]
    for (const f of files) {
      // Comments may name WSL (the one-time note's does); the strings and text on screen do not.
      const lines = readFileSync(f, 'utf8')
        .split(/\r?\n/)
        .filter((l) => !/^\s*(\/\*\*|\/\/|\*)/.test(l))
      for (const l of lines) expect(l, f).not.toMatch(/\bWSL\b/)
    }
  })
})
