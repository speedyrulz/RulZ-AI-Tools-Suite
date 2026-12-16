import { describe, expect, it } from 'vitest'
import { DEFAULT_SETTINGS } from '@shared/types'
import { DEFAULT_RECIPE } from '@shared/merge'
import { DiffService } from '../src/main/diffmap/service'
import { ExtractService } from '../src/main/extract/service'
import { GridService } from '../src/main/grid/service'
import { MergeRunner } from '../src/main/merge/runner'
import { BusyError, TargetError } from '../src/main/queue/busy'

// The queue tells "busy" and "wrong target" from a real failure by the error's class, never by its text.
describe('typed refusals the queue relies on', () => {
  it('an extract refused because a comparison runs is a BusyError, with the same text', async () => {
    const svc = new ExtractService({ wsl: {} as never, settings: () => DEFAULT_SETTINGS.ownServer, appVersion: 'x', otherRunning: () => true })
    const err = await svc.start({ kind: 'checkpoint', a: 'a', b: 'b', rank: 4, outputName: 'o' }).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BusyError)
    expect((err as Error).message).toBe('A comparison is running. Wait for it or cancel it.')
    expect(svc.isBusy).toBe(false)
  })

  it('an extract and a comparison are refused while fine-tunes are merged', async () => {
    const deps = { wsl: {} as never, settings: () => DEFAULT_SETTINGS.ownServer, appVersion: 'x', combineRunning: () => true }
    const text = 'A merge of fine-tunes is running. Wait for it or cancel it.'
    const err = await new ExtractService(deps).start({ kind: 'checkpoint', a: 'a', b: 'b', rank: 4, outputName: 'o' }).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BusyError)
    expect((err as Error).message).toBe(text)
    await expect(new DiffService(deps as never).start({ kind: 'checkpoint', a: 'a', b: 'b' } as never)).rejects.toThrow(text)
  })

  it('a sweep refused because scores are being made is a BusyError', async () => {
    const svc = new GridService({ client: () => ({}) as never, getConnection: async () => ({}) as never, appVersion: 'x', gridsDir: '.', externalBusy: () => 'Scores are being made.' } as never)
    const err = await svc.start({} as never).catch((e: unknown) => e)
    expect(err).toBeInstanceOf(BusyError)
    expect((err as Error).message).toBe('Scores are being made.')
  })

  it('a merge refused because another one starts or runs is a BusyError; no reachable server is a TargetError', async () => {
    let release: (v: { url: null; reachable: false; own: true; sharedQueueAccepted: false; version: null }) => void = () => undefined
    const conn = new Promise<{ url: null; reachable: false; own: true; sharedQueueAccepted: false; version: null }>((r) => {
      release = r
    })
    const runner = new MergeRunner({
      client: () => ({}) as never,
      wsl: {} as never,
      getConnection: () => conn,
      getOwnRecord: () => null,
      ownSettings: () => DEFAULT_SETTINGS.ownServer,
      onServerLog: () => () => undefined,
      appVersion: 'x'
    })
    const recipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'o' }
    const first = runner.start(recipe).catch((e: unknown) => e)
    expect(runner.isBusy()).toBe(true)
    const second = await runner.start(recipe).catch((e: unknown) => e)
    expect(second).toBeInstanceOf(BusyError)
    release({ url: null, reachable: false, own: true, sharedQueueAccepted: false, version: null })
    const firstErr = await first
    expect(firstErr).toBeInstanceOf(TargetError)
    expect((firstErr as Error).message).toBe('No ComfyUI server is reachable. Start the own server or check the connection.')
    expect(runner.isBusy()).toBe(false)
  })
})
