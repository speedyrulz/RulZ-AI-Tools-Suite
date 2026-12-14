// Open items of 2026-12-13, main side: the mixes handed over while a window unloads (UnloadSaves) and the report store's get()
// waiting for queued writes.
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QuantReportStore } from '../src/main/quant/reports'
import type { QuantMix } from '../src/shared/quant'

vi.setConfig({ testTimeout: 30000 })

vi.mock('electron', () => ({
  BrowserWindow: { getAllWindows: () => [], fromWebContents: (wc: unknown) => (wc === 'ours' ? {} : null) },
  ipcMain: { on: () => undefined, handle: () => undefined }
}))

let root: string
beforeEach(async () => {
  root = await mkdtemp(path.join(os.tmpdir(), 'mqo-unload-'))
})
afterEach(async () => {
  await rm(root, { recursive: true, force: true })
})

function reportText(): string {
  return JSON.stringify({
    schema: 'mqo/1',
    kind: 'report',
    created: '2026-11-30T10:00:00Z',
    model: { name: 'Model-X.safetensors', sha256: 'a'.repeat(64) },
    non_quantizable_bytes: 1000,
    baseline_step_ms: 120,
    layers: [{ name: 'blocks.0.attn', block: 'blocks.0', kind: 'linear', shape: [4, 4], params: 16, allowed: ['bf16', 'int8_convrot'], bytes: { bf16: 32, int8_convrot: 16 }, error: {}, time_ms: { bf16: 1, int8_convrot: 0.8 } }]
  })
}

function mix(id: string, name: string): QuantMix {
  return { id, name, settings: { mode: 'error_budget', budget: 0.5, targetGb: 0, speedWeight: 0.2, int8Threshold: 0.03, pins: {} }, createdAt: 1, updatedAt: 2 }
}

describe('QuantReportStore.get waits for queued writes', () => {
  it('returns the mixes of a save that was started just before', async () => {
    const store = new QuantReportStore({ dir: path.join(root, 'reports'), newId: () => 'rep-1' })
    await store.add(reportText(), { origin: 'imported', source: null, measureJobId: null })
    const saving = store.saveMixes('rep-1', [mix('m-1', 'Handed over')]) // not awaited, like a hand-over at unload
    const got = await store.get('rep-1')
    expect(got.mixes.map((m) => m.name)).toEqual(['Handed over'])
    await saving
  })

  it('the newest hand-over lands last: it is written after a save sent earlier', async () => {
    const store = new QuantReportStore({ dir: path.join(root, 'reports'), newId: () => 'rep-1' })
    await store.add(reportText(), { origin: 'imported', source: null, measureJobId: null })
    void store.saveMixes('rep-1', [mix('m-1', 'Older')])
    void store.saveMixes('rep-1', [mix('m-1', 'Newest')])
    expect((await store.get('rep-1')).mixes[0].name).toBe('Newest')
  })

  it('still reads after a queued write failed', async () => {
    const store = new QuantReportStore({ dir: path.join(root, 'reports'), newId: () => 'rep-1' })
    await store.add(reportText(), { origin: 'imported', source: null, measureJobId: null })
    const bad = store.saveMixes('rep-1', [mix('m-1', '')]).catch(() => 'failed')
    const got = await store.get('rep-1')
    expect(got.mixes).toEqual([])
    expect(await bad).toBe('failed')
  })
})

describe('UnloadSaves (the quant:saveMixesOnUnload handler)', () => {
  async function make(save: (id: string, mixes: QuantMix[]) => Promise<unknown>) {
    const { UnloadSaves } = await import('../src/main/quant/unloadSave')
    const fail = vi.fn()
    return { saves: new UnloadSaves({ save, fail }), fail }
  }

  it('the quit also waits for an ordinary save still being written (Codex review)', async () => {
    const { saves, fail } = await make(() => Promise.resolve())
    let release: () => void = () => undefined
    const save = new Promise<string>((r) => (release = () => r('ok')))
    const returned = saves.track(save, () => true)
    expect(saves.size).toBe(1)
    let idle = false
    void saves.whenIdle().then(() => (idle = true))
    await new Promise((r) => setTimeout(r, 20))
    expect(idle).toBe(false)
    release()
    expect(await returned).toBe('ok')
    await new Promise((r) => setTimeout(r, 0))
    expect(idle).toBe(true)
    expect(fail).not.toHaveBeenCalled()
  })

  it('a tracked save that fails: the page still gets the error; the dialog only when no window is left', async () => {
    const { saves, fail } = await make(() => Promise.resolve())
    await expect(saves.track(Promise.reject(new Error('disk full')), () => false)).rejects.toThrow('disk full')
    await saves.whenIdle()
    expect(fail).not.toHaveBeenCalled()
    await expect(saves.track(Promise.reject(new Error('disk full')), () => true)).rejects.toThrow('disk full')
    await saves.whenIdle()
    expect(fail).toHaveBeenCalledWith(expect.stringContaining('disk full'))
  })
  const top = (): { senderFrame: { parent: null }; returnValue?: unknown } => ({ senderFrame: { parent: null } })

  it('answers true at once, before the write ends', async () => {
    let release: () => void = () => undefined
    const save = vi.fn(() => new Promise<void>((r) => (release = r)))
    const { saves } = await make(save)
    const e = top()
    saves.handle(e, 'r1', [mix('m', 'A')])
    expect(e.returnValue).toBe(true)
    expect(save).toHaveBeenCalledWith('r1', [expect.objectContaining({ name: 'A' })])
    expect(saves.size).toBe(1)
    release()
    await saves.whenIdle()
    expect(saves.size).toBe(0)
  })

  it('refuses a sub frame, a foreign web contents and bad arguments with false', async () => {
    const save = vi.fn(async () => undefined)
    const { saves } = await make(save)
    const sub: { senderFrame: { parent: object }; returnValue?: unknown } = { senderFrame: { parent: {} } }
    saves.handle(sub, 'r1', [])
    expect(sub.returnValue).toBe(false)
    const foreign: { senderFrame: null; sender: string; returnValue?: unknown } = { senderFrame: null, sender: 'other' }
    saves.handle(foreign, 'r1', [])
    expect(foreign.returnValue).toBe(false)
    const badArgs = top()
    saves.handle(badArgs, 5, 'x')
    expect(badArgs.returnValue).toBe(false)
    expect(save).not.toHaveBeenCalled()
    // A frame that is already gone from one of our windows counts.
    const gone: { senderFrame: null; sender: string; returnValue?: unknown } = { senderFrame: null, sender: 'ours' }
    saves.handle(gone, 'r1', [])
    expect(gone.returnValue).toBe(true)
    expect(save).toHaveBeenCalledTimes(1)
  })

  it('whenIdle (what before-quit awaits) does not resolve until the write ends', async () => {
    let release: () => void = () => undefined
    const { saves } = await make(() => new Promise<void>((r) => (release = r)))
    saves.handle(top(), 'r1', [])
    let idle = false
    const waiting = saves.whenIdle().then(() => (idle = true))
    await new Promise((r) => setTimeout(r, 20))
    expect(idle).toBe(false)
    release()
    await waiting
    expect(idle).toBe(true)
  })

  it('a failed write is reported to the user and does not reject whenIdle', async () => {
    const { saves, fail } = await make(async () => {
      throw new Error('disk full')
    })
    saves.handle(top(), 'r1', [])
    await saves.whenIdle()
    expect(fail).toHaveBeenCalledTimes(1)
    expect(fail.mock.calls[0][0]).toContain('disk full')
  })

  it('a save that throws synchronously is reported too', async () => {
    const { saves, fail } = await make(() => {
      throw new Error('boom')
    })
    const e = top()
    saves.handle(e, 'r1', [])
    expect(e.returnValue).toBe(true)
    await saves.whenIdle()
    expect(fail).toHaveBeenCalledTimes(1)
  })
})
