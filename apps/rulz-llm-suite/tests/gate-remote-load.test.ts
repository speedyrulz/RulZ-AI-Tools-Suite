// A rental load from the window (remote:load) follows instances:load's gate rule (docs/guided-writing-design.md,
// section 3): refused while a job holds the model gate, unless the caller passes that job's token. The real remote
// service with main's real gate check; nothing is rented, nothing reaches the network (building the service reads no file).
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LOAD_CONFIG } from '@shared/defaults'
import { GateIpc } from '../src/main/gateIpc'
import { ModelGate } from '../src/main/modelGate'
import { createRemoteService } from '../src/main/remote/service'

describe('remote:load and the model gate', () => {
  let dir: string
  let gate: ModelGate
  let ipc: GateIpc
  let loadOn: ReturnType<typeof vi.fn>
  let load: (rentalId: number, modelId: string, config: null, gateToken?: string, owner?: number) => Promise<unknown>

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'rulz-gate-remote-'))
    gate = new ModelGate()
    let n = 0
    ipc = new GateIpc({ gate, broadcast: () => undefined, newToken: () => `t${++n}` })
    loadOn = vi.fn(async () => {
      throw new Error('loadOn must not be reached in these tests')
    })
    const remote = createRemoteService({
      userData: dir,
      homedir: dir,
      env: {},
      safeStorage: { isEncryptionAvailable: () => false, encryptString: (t) => Buffer.from(t), decryptString: (d) => d.toString() },
      getLocalModel: () => undefined,
      getAdapter: () => undefined,
      getDefaults: () => DEFAULT_LOAD_CONFIG,
      draftFor: () => undefined,
      adapterBytes: () => 0,
      localEngineBuild: async () => null,
      loadOn: loadOn as never,
      isLoaded: () => false,
      guardLoad: (owner, token, run) => ipc.guardLoad(owner, token, false, run),
      forgetDefaults: () => undefined,
      onStopping: async () => undefined,
      onChange: () => undefined,
      onModels: () => undefined
    })
    load = remote.handlers['remote:load'] as never
  })

  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  // Past the gate, the load stops at the next check: no such remote model is saved in this empty folder.
  const PAST_GATE = 'That remote model is not saved any more.'

  it('is refused with who holds the model while another job holds the gate, and starts nothing', async () => {
    gate.take('guided:1')
    await expect(load(1, 'vast/m', null)).rejects.toThrow('LLM Suite is already writing a guided writing step on the computer.')
    // A window job's token is no good for another holder's gate either.
    await expect(load(1, 'vast/m', null, 'not-a-token')).rejects.toThrow('LLM Suite is already writing a guided writing step on the computer.')
    expect(loadOn).not.toHaveBeenCalled()
  })

  it('goes on with the holder\'s token, and when nobody holds the gate', async () => {
    const r = ipc.take(1, 'chat:1')
    if (!('token' in r)) throw new Error('take refused')
    await expect(load(1, 'vast/m', null, r.token, 1)).rejects.toThrow(PAST_GATE)
    // The same token from another window is refused.
    await expect(load(1, 'vast/m', null, r.token, 2)).rejects.toThrow('LLM Suite is already writing a chat reply on the computer.')
    // Without the token, the holder's own window is refused too (fail closed).
    await expect(load(1, 'vast/m', null)).rejects.toThrow('LLM Suite is already writing a chat reply on the computer.')
    ipc.release(1, r.token)
    // Free: the load holds the gate itself ('load:') and lets go once it has ended, here with a failure.
    const seen: (string | null)[] = []
    gate.subscribe((h) => seen.push(h))
    await expect(load(1, 'vast/m', null, undefined, 1)).rejects.toThrow(PAST_GATE)
    expect(seen).toEqual([expect.stringMatching(/^load:/), null])
  })
})
