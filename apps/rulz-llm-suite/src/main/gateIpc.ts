// The model gate for the window (docs/guided-writing-design.md, section 3). The window takes the gate over IPC for a
// whole job and gets a token; its requests to a model on this PC or a rental carry that token, and one without it is
// refused (fail closed). Loading, unloading or switching a model from the window is refused while someone else holds
// the gate, and a load outside any job holds the gate itself until it ends. A token belongs to the window that took it:
// another window's token is refused, and when the window reloads, crashes or closes, its tokens are released.
// No Electron here: index.ts wires the channels and the window's lifetime, so tests run this as it is.
import { randomUUID } from 'node:crypto'
import { isCloudModelId } from '@shared/cloud'
import type { GateStatus, GateTakeResult } from '@shared/ipc'
import type { ModelGate } from './modelGate'

/** The holders the window may take: its chat turns, its Writing actions, its writing benchmark and its side-by-side compare. */
export const WINDOW_HOLDER_PREFIXES = ['chat:', 'editor:', 'wbench:', 'compare:'] as const

const MAX_HOLDER = 120

/** The sentence for a window request to a local model that was not started inside a job holding the gate. */
export const NOT_RESERVED = 'LLM Suite did not reserve the model for this request. Try again.'

/** A model at OpenRouter: nothing on this PC or a rental is used, so it is not gated. Unknown models count as local. */
export const isCloudTarget = (modelId: unknown): boolean => typeof modelId === 'string' && isCloudModelId(modelId)

export interface GateIpcDeps {
  gate: ModelGate
  /** Sends gate:changed to the window. */
  broadcast(status: GateStatus): void
  newToken?: () => string
}

interface Held {
  owner: number
  holder: string
  release: () => void
}

interface LoadHold {
  holder: string
  release: () => void
  /** Loads and unloads running under it. */
  count: number
}

export class GateIpc {
  /** At most one entry: the gate has one holder. */
  private tokens = new Map<string, Held>()
  private loads = 0
  /** The 'load:' hold now (loads and unloads outside any job share it), or null. */
  private loadHold: LoadHold | null = null

  constructor(private readonly deps: GateIpcDeps) {
    // Every change, from any taker (main's own jobs included), goes to the window.
    deps.gate.subscribe(() => deps.broadcast(this.status()))
  }

  /** gate:take from the window `owner` (its webContents id). */
  take(owner: number, holder: unknown): GateTakeResult {
    if (typeof holder !== 'string' || holder.length > MAX_HOLDER || !WINDOW_HOLDER_PREFIXES.some((p) => holder.startsWith(p))) {
      return { refused: 'That model job is not known.' }
    }
    const got = this.deps.gate.take(holder)
    if (typeof got === 'string') return { refused: got }
    const token = (this.deps.newToken ?? randomUUID)()
    this.tokens.set(token, { owner, holder, release: got })
    return { token }
  }

  /** gate:release: only the window that took the token can give it back; an unknown token is ignored. */
  release(owner: number, token: unknown): void {
    if (typeof token !== 'string') return
    const held = this.tokens.get(token)
    if (!held || held.owner !== owner) return
    this.tokens.delete(token)
    held.release()
  }

  /** The window `owner` reloaded, crashed or closed: everything it held is released. */
  releaseOwner(owner: number): void {
    for (const [token, held] of [...this.tokens]) {
      if (held.owner !== owner) continue
      this.tokens.delete(token)
      held.release()
    }
  }

  status(): GateStatus {
    return { heldBy: this.deps.gate.heldBy(), reason: this.deps.gate.busyReason() }
  }

  /** True when `token` is the token of the window job that holds the gate now, and was taken by the window `owner`. */
  isHolder(owner: number, token: unknown): boolean {
    return typeof token === 'string' && this.tokens.get(token)?.owner === owner
  }

  /**
   * chat:start from the window `owner`: a request to a model on this PC or a rental is refused (throws the sentence)
   * unless it carries the current holder's token, taken by that same window. A request to an OpenRouter model passes.
   */
  checkRequest(owner: number, req: { modelId?: unknown; gateToken?: unknown } | null | undefined): void {
    if (isCloudTarget(req?.modelId)) return
    if (this.isHolder(owner, req?.gateToken)) return
    throw new Error(this.deps.gate.busyReason() ?? NOT_RESERVED)
  }

  /**
   * The check alone (no hold): refused (throws the sentence) while the gate is held, unless `token` is the holder's
   * token from this window. `cloud`: the target is an OpenRouter model, which loads nothing here.
   */
  checkLoad(owner: number, token: unknown, cloud = false): void {
    if (cloud) return
    const held = this.deps.gate.busyReason()
    if (held && !this.isHolder(owner, token)) throw new Error(held)
  }

  /**
   * instances:load / ensure / unload / unloadAll and remote:load from the window `owner`. With the holder's token (a job
   * that loads its own model) the load runs inside that job's hold. Without it, the load is refused while a job holds
   * the gate; when the gate is free it takes it itself ('load:') until the load has ended or failed, so no job can start
   * while the model changes under it. Loads and unloads outside any job (the user's own, the API server's) share one
   * 'load:' hold, released when the last of them has settled: Cancel loading and Eject run during a load, and the
   * gate stays taken until the unload has finished too. An OpenRouter target loads nothing here and runs as it is.
   */
  async guardLoad<T>(owner: number, token: unknown, cloud: boolean, run: () => Promise<T> | T): Promise<T> {
    if (cloud || this.isHolder(owner, token)) return run()
    const current = this.loadHold
    if (current && this.deps.gate.heldBy() === current.holder) return this.underLoadHold(current, run)
    const holder = `load:${++this.loads}`
    const got = this.deps.gate.take(holder)
    if (typeof got === 'string') throw new Error(got)
    const hold: LoadHold = { holder, release: got, count: 0 }
    this.loadHold = hold
    return this.underLoadHold(hold, run)
  }

  /** The sentence when a job holds the gate (a load outside any job does not count: another one shares it), else null. */
  jobBusyReason(): string | null {
    const held = this.deps.gate.heldBy()
    if (!held || held === this.loadHold?.holder) return null
    return this.deps.gate.busyReason()
  }

  /** instances:unload / unloadAll: the same rule as a load (guardLoad). */
  guardUnload<T>(owner: number, token: unknown, cloud: boolean, run: () => Promise<T> | T): Promise<T> {
    return this.guardLoad(owner, token, cloud, run)
  }

  /**
   * A model load, reload or unload started by the local API server (src/main/server/apiServer.ts): the same rule as one
   * from the window with no token. Refused (throws the holder's sentence) while a job holds the gate.
   */
  guardServerLoad<T>(run: () => Promise<T> | T): Promise<T> {
    return this.guardLoad(0, undefined, false, run)
  }

  /** Runs `run` as one share of the 'load:' hold: the gate is released when the last share has settled. */
  private async underLoadHold<T>(hold: LoadHold, run: () => Promise<T> | T): Promise<T> {
    hold.count++
    try {
      return await run()
    } finally {
      if (--hold.count === 0) {
        if (this.loadHold === hold) this.loadHold = null
        hold.release()
      }
    }
  }

}

/** The part of Electron's WebContents that watchGateOwner uses. */
export interface GateOwnerEvents {
  id: number
  on(event: 'did-start-navigation', listener: (details: { isMainFrame: boolean; isSameDocument: boolean }) => void): unknown
  on(event: 'did-navigate' | 'render-process-gone', listener: () => void): unknown
  once(event: 'destroyed', listener: () => void): unknown
}

/**
 * Releases everything the window `sender` holds when its page goes away: a new page starts loading in the main frame
 * (a reload), that page commits, its renderer process is gone, or it is destroyed. The drop at the commit catches a
 * take the old page sent after the navigation had started: it lands after the first drop, under the same window id,
 * and nothing of the old page runs after the commit. Same-document and subframe navigations keep the tokens.
 */
export function watchGateOwner(sender: GateOwnerEvents, ipc: Pick<GateIpc, 'releaseOwner'>): void {
  const id = sender.id
  const drop = (): void => ipc.releaseOwner(id)
  sender.on('did-start-navigation', (details) => {
    if (details.isMainFrame && !details.isSameDocument) drop()
  })
  // did-navigate fires for the main frame's cross-document navigations only.
  sender.on('did-navigate', drop)
  sender.on('render-process-gone', drop)
  sender.once('destroyed', drop)
}
