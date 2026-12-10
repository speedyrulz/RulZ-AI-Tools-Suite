// The model gate for the window (src/main/gateIpc.ts, docs/guided-writing-design.md section 3): tokens per window,
// fail-closed chat requests to local models, and model loads refused while someone else holds the gate.
import { describe, expect, it } from 'vitest'
import type { GateStatus } from '@shared/ipc'
import { GateIpc, NOT_RESERVED, watchGateOwner, type GateOwnerEvents } from '../src/main/gateIpc'
import { ModelGate } from '../src/main/modelGate'

const WIN = 1
const OTHER = 2
const LOCAL = 'models/qwen.gguf'
const RENTAL = 'vast/qwen.gguf'
const CLOUD = 'openrouter/meta/llama'

function make() {
  const gate = new ModelGate()
  const sent: GateStatus[] = []
  let n = 0
  const ipc = new GateIpc({ gate, broadcast: (s) => void sent.push(s), newToken: () => `t${++n}` })
  const token = (r: ReturnType<GateIpc['take']>): string => {
    if (!('token' in r)) throw new Error(`refused: ${r.refused}`)
    return r.token
  }
  return { gate, ipc, sent, token }
}

describe('GateIpc', () => {
  it('takes, reports and releases the gate for a window job', () => {
    const { ipc, sent, token } = make()
    expect(ipc.status()).toEqual({ heldBy: null, reason: null })
    const t = token(ipc.take(WIN, 'chat:abc'))
    expect(ipc.status()).toEqual({ heldBy: 'chat:abc', reason: 'LLM Suite is already writing a chat reply on the computer.' })
    // A second job is refused with the sentence, whoever asks.
    expect(ipc.take(WIN, 'editor:x')).toEqual({ refused: 'LLM Suite is already writing a chat reply on the computer.' })
    // Another window cannot release it, nor can an unknown token.
    ipc.release(OTHER, t)
    ipc.release(WIN, 'nope')
    expect(ipc.status().heldBy).toBe('chat:abc')
    ipc.release(WIN, t)
    expect(ipc.status()).toEqual({ heldBy: null, reason: null })
    // Releasing twice is harmless.
    ipc.release(WIN, t)
    expect(sent.map((s) => s.heldBy)).toEqual(['chat:abc', null])
  })

  it('takes only the holders a window may take', () => {
    const { ipc } = make()
    for (const holder of ['reload:x', 'adventure:1', 'guided:1', 'bench:run', 'batch:run', 42, null, `chat:${'x'.repeat(200)}`]) {
      expect(ipc.take(WIN, holder)).toEqual({ refused: 'That model job is not known.' })
    }
    expect(ipc.status().heldBy).toBeNull()
  })

  it('broadcasts changes made by main-side takers too', () => {
    const { gate, sent } = make()
    const release = gate.take('adventure:1') as () => void
    release()
    expect(sent).toEqual([
      { heldBy: 'adventure:1', reason: 'LLM Suite is already writing an adventure on the computer.' },
      { heldBy: null, reason: null }
    ])
  })

  it('releases every token of a window that reloaded, crashed or closed, and only its own', () => {
    const { ipc, token } = make()
    token(ipc.take(OTHER, 'wbench:1'))
    ipc.releaseOwner(WIN)
    expect(ipc.status().heldBy).toBe('wbench:1')
    ipc.releaseOwner(OTHER)
    expect(ipc.status().heldBy).toBeNull()
    const t = token(ipc.take(WIN, 'chat:2'))
    ipc.releaseOwner(WIN)
    expect(ipc.isHolder(WIN, t)).toBe(false)
    expect(() => ipc.checkRequest(WIN, { modelId: LOCAL, gateToken: t })).toThrow(NOT_RESERVED)
  })

  describe('chat:start', () => {
    it('refuses a request to a local model or a rental without the holder token (fail closed, even when the gate is free)', () => {
      const { ipc } = make()
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL })).toThrow(NOT_RESERVED)
      expect(() => ipc.checkRequest(WIN, { modelId: RENTAL })).toThrow(NOT_RESERVED)
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL, gateToken: 'made-up' })).toThrow(NOT_RESERVED)
      expect(() => ipc.checkRequest(WIN, undefined)).toThrow(NOT_RESERVED)
    })

    it('refuses with the holder sentence while another job holds the gate, and accepts the holder token', () => {
      const { gate, ipc, token } = make()
      const release = gate.take('guided:1') as () => void
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL })).toThrow('LLM Suite is already writing a guided writing step on the computer.')
      release()
      const t = token(ipc.take(WIN, 'chat:1'))
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL, gateToken: t })).not.toThrow()
      expect(() => ipc.checkRequest(WIN, { modelId: RENTAL, gateToken: t })).not.toThrow()
      // A wrong token is refused with the sentence of the job that holds it.
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL, gateToken: 'wrong' })).toThrow('LLM Suite is already writing a chat reply on the computer.')
    })

    it('lets a request to an OpenRouter model through, gate held or not', () => {
      const { gate, ipc } = make()
      expect(() => ipc.checkRequest(WIN, { modelId: CLOUD })).not.toThrow()
      gate.take('adventure:1')
      expect(() => ipc.checkRequest(WIN, { modelId: CLOUD })).not.toThrow()
    })
  })

  describe('model loads', () => {
    it('are free while nobody holds the gate', () => {
      const { ipc } = make()
      expect(() => ipc.checkLoad(WIN, undefined)).not.toThrow()
    })

    it('are refused while the gate is held, unless the caller passes the holder token', () => {
      const { gate, ipc, token } = make()
      const release = gate.take('writing:1') as () => void
      expect(() => ipc.checkLoad(WIN, undefined)).toThrow('LLM Suite is already writing a Writing action from a phone on the computer.')
      expect(() => ipc.checkLoad(WIN, 't1')).toThrow(/Writing action from a phone/)
      release()
      const t = token(ipc.take(WIN, 'editor:1'))
      expect(() => ipc.checkLoad(WIN, t)).not.toThrow()
      expect(() => ipc.checkLoad(WIN, undefined)).toThrow('LLM Suite is already writing a Writing action on the computer.')
      // A mode reload holds it too.
      ipc.release(WIN, t)
      gate.take('reload:1')
      expect(() => ipc.checkLoad(WIN, undefined)).toThrow('LLM Suite is loading a model.')
    })

    it('outside any job hold the gate themselves until the load has ended or failed', async () => {
      const { gate, ipc } = make()
      let during: string | null = null
      const inst = await ipc.guardLoad(WIN, undefined, false, async () => {
        during = gate.heldBy()
        // While it loads, no job can start. Another load outside any job shares the hold.
        expect(ipc.take(WIN, 'chat:1')).toEqual({ refused: 'LLM Suite is loading a model on the computer.' })
        expect(gate.take('guided:1')).toBe('LLM Suite is loading a model on the computer.')
        expect(await ipc.guardLoad(OTHER, undefined, false, async () => gate.heldBy())).toBe(during)
        expect(gate.heldBy()).toBe(during)
        return 'loaded'
      })
      expect(inst).toBe('loaded')
      expect(during).toMatch(/^load:/)
      expect(gate.heldBy()).toBeNull()
      await expect(ipc.guardLoad(WIN, undefined, false, async () => Promise.reject(new Error('no memory')))).rejects.toThrow('no memory')
      expect(gate.heldBy()).toBeNull()
    })

    it('are refused while a job holds the gate, and run nothing', async () => {
      const { gate, ipc } = make()
      gate.take('adventure:1')
      let ran = false
      await expect(ipc.guardLoad(WIN, undefined, false, async () => (ran = true))).rejects.toThrow('LLM Suite is already writing an adventure on the computer.')
      expect(ran).toBe(false)
    })

    it('inside a job with its token run under that hold, with no second take', async () => {
      const { gate, ipc, token } = make()
      const t = token(ipc.take(WIN, 'editor:1'))
      let during: string | null = null
      await ipc.guardLoad(WIN, t, false, async () => (during = gate.heldBy()))
      expect(during).toBe('editor:1')
      expect(gate.heldBy()).toBe('editor:1')
    })

    it('of an OpenRouter model run while the gate is held', async () => {
      const { gate, ipc } = make()
      gate.take('adventure:1')
      expect(await ipc.guardLoad(WIN, undefined, true, async () => 'cloud')).toBe('cloud')
    })
  })

  describe('unloads', () => {
    it('run during a load the user started (Cancel loading, Eject), and that load lets go when it ends', async () => {
      const { gate, ipc } = make()
      let finishLoad: (v: string) => void = () => undefined
      const load = ipc.guardLoad(WIN, undefined, false, () => new Promise<string>((r) => (finishLoad = r)))
      expect(gate.heldBy()).toMatch(/^load:/)
      // The cancel: an unload with no token while only the load holds the gate.
      let unloaded = false
      await ipc.guardUnload(WIN, undefined, false, async () => (unloaded = true))
      expect(unloaded).toBe(true)
      expect(await ipc.guardUnload(WIN, undefined, false, async () => 'all')).toBe('all')
      finishLoad('cancelled')
      await load
      expect(gate.heldBy()).toBeNull()
    })

    it('keep the load hold until every load and unload under it has settled (Eject All outlasting the load)', async () => {
      const { gate, ipc } = make()
      let finishLoad: () => void = () => undefined
      let finishUnload: () => void = () => undefined
      const load = ipc.guardLoad(WIN, undefined, false, () => new Promise<void>((r) => (finishLoad = r)))
      const holder = gate.heldBy()
      const unload = ipc.guardUnload(WIN, undefined, false, () => new Promise<void>((r) => (finishUnload = r)))
      // The load is cancelled and ends first; the instances are still stopping.
      finishLoad()
      await load
      expect(gate.heldBy()).toBe(holder)
      expect(ipc.take(WIN, 'chat:1')).toEqual({ refused: 'LLM Suite is loading a model on the computer.' })
      finishUnload()
      await unload
      expect(gate.heldBy()).toBeNull()
      // The next load outside a job takes a new hold.
      await ipc.guardLoad(WIN, undefined, false, async () => expect(gate.heldBy()).not.toBe(holder))
      expect(gate.heldBy()).toBeNull()
    })

    it('from the API server follow the same rule: refused under a job, sharing the load hold otherwise', async () => {
      const { gate, ipc } = make()
      const release = gate.take('adventure:1') as () => void
      let ran = false
      await expect(ipc.guardServerLoad(async () => (ran = true))).rejects.toThrow('LLM Suite is already writing an adventure on the computer.')
      expect(ran).toBe(false)
      release()
      expect(await ipc.guardServerLoad(async () => gate.heldBy())).toMatch(/^load:/)
      expect(gate.heldBy()).toBeNull()
    })

    it('are refused while a job holds the gate, unless with its token, and hold it themselves when it is free', async () => {
      const { gate, ipc, token } = make()
      const release = gate.take('guided:1') as () => void
      await expect(ipc.guardUnload(WIN, undefined, false, async () => 'x')).rejects.toThrow('LLM Suite is already writing a guided writing step on the computer.')
      release()
      const t = token(ipc.take(WIN, 'chat:1'))
      expect(await ipc.guardUnload(WIN, t, false, async () => gate.heldBy())).toBe('chat:1')
      await expect(ipc.guardUnload(WIN, undefined, false, async () => 'x')).rejects.toThrow('LLM Suite is already writing a chat reply on the computer.')
      ipc.release(WIN, t)
      expect(await ipc.guardUnload(WIN, undefined, false, async () => gate.heldBy())).toMatch(/^load:/)
      expect(gate.heldBy()).toBeNull()
    })
  })

  describe('a window whose page goes away', () => {
    const fakeSender = (id: number) => {
      const on: Record<string, ((d?: unknown) => void)[]> = {}
      const add = (ev: string, fn: (d?: unknown) => void): void => void (on[ev] = [...(on[ev] ?? []), fn])
      const sender = { id, on: add, once: add } as unknown as GateOwnerEvents
      const fire = (ev: string, d?: unknown): void => (on[ev] ?? []).forEach((fn) => fn(d))
      return { sender, fire }
    }

    it('loses a take the old page sent after the reload started, at the commit', () => {
      const { ipc, token } = make()
      const { sender, fire } = fakeSender(WIN)
      watchGateOwner(sender, ipc)
      token(ipc.take(WIN, 'chat:old'))
      fire('did-start-navigation', { isMainFrame: true, isSameDocument: false })
      expect(ipc.status().heldBy).toBeNull()
      // The old page's take lands between the start of the reload and its commit.
      token(ipc.take(WIN, 'chat:late'))
      expect(ipc.status().heldBy).toBe('chat:late')
      fire('did-navigate')
      expect(ipc.status().heldBy).toBeNull()
    })

    it('keeps its tokens through same-document and subframe navigations, and loses them on a crash or close', () => {
      const { ipc, token } = make()
      const { sender, fire } = fakeSender(WIN)
      watchGateOwner(sender, ipc)
      token(ipc.take(WIN, 'chat:1'))
      fire('did-start-navigation', { isMainFrame: true, isSameDocument: true })
      fire('did-start-navigation', { isMainFrame: false, isSameDocument: false })
      expect(ipc.status().heldBy).toBe('chat:1')
      fire('render-process-gone')
      expect(ipc.status().heldBy).toBeNull()
      token(ipc.take(WIN, 'chat:2'))
      fire('destroyed')
      expect(ipc.status().heldBy).toBeNull()
    })
  })

  describe('a token counts only from the window that took it', () => {
    it('another window cannot send a request or load with it', async () => {
      const { ipc, token } = make()
      const t = token(ipc.take(WIN, 'chat:1'))
      expect(() => ipc.checkRequest(OTHER, { modelId: LOCAL, gateToken: t })).toThrow('LLM Suite is already writing a chat reply on the computer.')
      expect(() => ipc.checkLoad(OTHER, t)).toThrow('LLM Suite is already writing a chat reply on the computer.')
      let ran = false
      await expect(ipc.guardLoad(OTHER, t, false, async () => (ran = true))).rejects.toThrow('LLM Suite is already writing a chat reply on the computer.')
      expect(ran).toBe(false)
      expect(ipc.isHolder(OTHER, t)).toBe(false)
      // The window that took it can.
      expect(() => ipc.checkRequest(WIN, { modelId: LOCAL, gateToken: t })).not.toThrow()
    })
  })

  describe('OpenRouter loads', () => {
    it('of an OpenRouter model load nothing here and pass', () => {
      const { gate, ipc } = make()
      gate.take('adventure:1')
      expect(() => ipc.checkLoad(WIN, undefined, true)).not.toThrow()
    })
  })
})
