// The model gate as main runs it (src/main/modelGate.ts + src/main/gateIpc.ts), for the renderer stores' fake IPC:
// gate:take / gate:release / gate:status answer as main does, and chat:start and instances:* are checked the same way
// (a request to a local model without the holder's token is refused). Tests that fake window.rulz.invoke call
// `gate.handle(channel, args)` first and use its value when it returns one.
import { GateIpc, isCloudTarget } from '../../src/main/gateIpc'
import { ModelGate } from '../../src/main/modelGate'
import type { GateStatus } from '../../src/shared/ipc'

export interface GateFake {
  gate: ModelGate
  ipc: GateIpc
  /** Every holder taken over gate:take, in order. */
  taken: string[]
  /**
   * Answers the gate channels ({ value }), throws what main would throw for a refused chat:start or instances:* call,
   * and returns null for any other channel (and for a chat:start or load that passes), which the fake then answers itself.
   */
  handle(channel: string, args: unknown[]): { value: unknown } | null
}

/**
 * `broadcast` gets every gate:changed main would send, as main sends it: inside the take or release, so before the
 * gate:take answer reaches the window. Pass the test's gate:changed listener(s) to check the window's own broadcasts.
 */
export function gateFake(owner = 1, broadcast: (s: GateStatus) => void = () => undefined): GateFake {
  const gate = new ModelGate()
  let n = 0
  const ipc = new GateIpc({ gate, broadcast, newToken: () => `gate-token-${++n}` })
  const taken: string[] = []
  return {
    gate,
    ipc,
    taken,
    handle(channel, args) {
      if (channel === 'gate:take') {
        const r = ipc.take(owner, args[0])
        if ('token' in r) taken.push(args[0] as string)
        return { value: r }
      }
      if (channel === 'gate:release') return { value: ipc.release(owner, args[0]) }
      if (channel === 'gate:status') return { value: ipc.status() }
      // Loads in these fakes end at once, so the check alone stands in for guardLoad's hold.
      if (channel === 'chat:start') ipc.checkRequest(owner, args[0] as { modelId?: unknown; gateToken?: unknown })
      if (channel === 'instances:load' || channel === 'instances:ensure') ipc.checkLoad(owner, args[2], isCloudTarget(args[0]))
      // As guardUnload: an unload runs while only a load from the window ('load:') holds the gate.
      const loading = gate.heldBy()?.startsWith('load:') ?? false
      if (channel === 'instances:unload' && !loading) ipc.checkLoad(owner, args[1])
      if (channel === 'instances:unloadAll' && !loading) ipc.checkLoad(owner, args[0])
      return null
    }
  }
}
