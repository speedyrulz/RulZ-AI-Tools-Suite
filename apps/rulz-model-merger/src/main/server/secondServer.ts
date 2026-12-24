// The second server of a sweep on two cards: another OwnServer with its own process, server.json, port and log, on the other
// graphics card. The user never starts or stops it. A sweep starts it and gives it back with release(), which goes on until the
// process is known to be gone; the app stops it when it closes. Everything it is started with comes from the settings the
// first server was started with (its launch snapshot), never from the settings of the moment, so both run the same ComfyUI
// with the same folders.
import { EventEmitter } from 'node:events'
import { promises as fs } from 'node:fs'
import { win32 } from 'node:path'
import { GRID_MEMORY_CODE, GRID_START_CANCELLED, type GridCard, type GridTwoGpuIssue } from '@shared/grid'
import type { GpuInfo, OwnServerSettings, RunningServer, ServerState } from '@shared/types'
import { RAM_WARN_SHARE } from '../merge/inspect'
import { resolveModelsDir, sourcePath, type ModelKind } from '../merge/modelFiles'
import { BusyError, TargetError } from '../queue/busy'
import { freeMemoryBytes } from '../win/system'
import { baseDirOf } from './launch'
import type { OwnServer } from './ownServer'
import { isUsableFolderPath, runPreflight, type PreflightDeps } from './preflight'

const GIB = 1024 ** 3
const gib = (n: number): string => (n / GIB).toFixed(1)

export const SECOND_STOPPING = 'The second server of the last sweep is still being stopped. Wait a moment and try again.'

/** The files the second server loads for one image: the models and the LoRAs. */
export interface SecondServerFiles {
  models: Array<{ kind: ModelKind; name: string }>
  loras: string[]
  /** A sweep over LoRA files: these are loaded one at a time, in place of each other. */
  oneLoraOf?: string[]
}

export interface SecondServerDeps {
  /** The app's own server, which the user runs. */
  first: OwnServer
  /** Builds the second OwnServer; its settings and input folder are asked through these two. */
  make: (settings: () => OwnServerSettings, inputDirectory: () => string | null) => OwnServer
  listGpus: () => Promise<GpuInfo[]>
  /** Compute capability by GPU index; {} when not known. */
  computeCaps: () => Promise<Record<number, number>>
  /** The ComfyUI server at a URL, or null when none answered within timeoutMs. */
  probe: (url: string, gpus: GpuInfo[], timeoutMs: number) => Promise<RunningServer | null>
  /** What another job of this app does on that GPU ("A Quantize measurement"), or null. */
  gpuHeldByApp?: (index: number) => string | null
  /** Wait between tries to confirm a stop. Default 10 s. */
  retryMs?: number
  now?: () => number
  /** Test hooks. */
  isFile?: PreflightDeps['isFile']
  scanPorts?: (start: number, reserved: readonly number[]) => Promise<{ port: number | null; listening: Set<number> }>
  freeMemory?: () => number | null
  fileSize?: (path: string) => Promise<number | null>
  modelsDir?: (s: OwnServerSettings) => Promise<string>
}

export interface SecondServerStart {
  card: GridCard
  /** Codes the user agreed to. */
  confirmed: string[]
  files: SecondServerFiles
  /** From begin(), taken before anything was awaited: a release() since then cancels this start. */
  ticket: number
  /** The checks are done and the process is started now. */
  onStarting?: () => void
}

const sizeOnDisk = async (path: string): Promise<number | null> => {
  try {
    const st = await fs.stat(path)
    return st.isFile() ? st.size : null
  } catch {
    return null
  }
}

const portOf = (url: string): number | null => {
  try {
    return Number(new URL(url).port) || null
  } catch {
    return null
  }
}

/** Events: 'state' (ServerState), 'log' (text), 'firstDown' (why the first server is not running any more). */
export class SecondServer extends EventEmitter {
  private readonly server: OwnServer
  /** The settings of the start in hand: the first server's snapshot with another base folder and card. */
  private derived: OwnServerSettings | null = null
  private input: string | null = null
  /** The card and port held from the start until the process is known to be gone. */
  private card: GridCard | null = null
  private port: number | null = null
  private closed = false
  private releasing: Promise<void> | null = null
  private stale: Promise<void> = Promise.resolve()

  constructor(private readonly d: SecondServerDeps) {
    super()
    this.server = d.make(
      () => {
        if (!this.derived) throw new Error('The second server has no settings yet.')
        return this.derived
      },
      () => this.input
    )
    this.server.on('state', (s: ServerState) => this.emit('state', s))
    this.server.on('log', (text: string) => this.emit('log', text))
    d.first.on('state', (s: ServerState) => {
      if (s.status !== 'stopping' && s.status !== 'stopped' && s.status !== 'error') return
      const why = s.status === 'error' && s.error ? s.error.split('\n')[0] : "The app's own ComfyUI server was stopped."
      this.emit('firstDown', `${why} A sweep on two cards needs it, so the sweep ended.`)
    })
  }

  state(): ServerState {
    return this.server.state()
  }

  logTail(): string {
    return this.server.logTail()
  }

  /** The GPU index the second server holds, also while it starts or stops; null when it holds none. */
  gpu(): number | null {
    return this.card?.index ?? null
  }

  /** The port it uses or is about to use: the first server must not take it. */
  reservedPorts(): number[] {
    return this.port === null ? [] : [this.port]
  }

  // ---------------------------------------------------------------- cards

  /** The card the first server runs on; null when it does not run, or runs on the CPU. */
  firstCard(): GridCard | null {
    if (this.d.first.state().status !== 'running') return null
    const device = this.d.first.launchSettings()?.device
    return device?.kind === 'gpu' ? { index: device.index, name: device.name } : null
  }

  async otherCards(first: GridCard): Promise<GridCard[]> {
    const gpus = await this.d.listGpus().catch(() => [] as GpuInfo[])
    return gpus.filter((g) => g.index !== first.index).map((g) => ({ index: g.index, name: g.name }))
  }

  computeCaps(): Promise<Record<number, number>> {
    return this.d.computeCaps().catch(() => ({}))
  }

  // ---------------------------------------------------------------- checks

  /** The first server's launch settings with the second base folder and card. minFreeRamGiB is not used here: memory() looks. */
  private settingsFor(card: GridCard): { settings: OwnServerSettings; firstPort: number; input: string } {
    const snap = this.d.first.launchSettings()
    const port = this.d.first.state().port
    if (!snap || port === null) throw new TargetError('The own server is not running. Start it on the Server page.')
    const base = baseDirOf(snap)
    return {
      settings: { ...snap, baseDir: `${base}-2`, device: { kind: 'gpu', index: card.index, name: card.name }, minFreeRamGiB: 0 },
      firstPort: port,
      input: win32.join(base, 'input')
    }
  }

  /** Whether the files the second server loads fit in the memory that is free now. Only ever a warning. */
  async memory(files: SecondServerFiles): Promise<{ needBytes: number | null; freeBytes: number | null; issue: GridTwoGpuIssue | null }> {
    const free = (this.d.freeMemory ?? freeMemoryBytes)()
    const freeBytes = free !== null && Number.isFinite(free) && free > 0 ? free : null
    let needBytes: number | null = null
    const snap = this.d.first.launchSettings()
    if (snap) {
      const size = this.d.fileSize ?? sizeOnDisk
      try {
        const root = await (this.d.modelsDir ?? resolveModelsDir)(snap)
        const sizeOf = async (kind: ModelKind, name: string): Promise<number | null> => {
          try {
            return await size(sourcePath(root, kind, name))
          } catch {
            return null
          }
        }
        const models = (await Promise.all(files.models.map((m) => sizeOf(m.kind, m.name)))).filter((n): n is number => n !== null)
        const loraSizes = async (names: string[]): Promise<number[]> => (await Promise.all(names.map((n) => sizeOf('lora', n)))).filter((n): n is number => n !== null)
        const loras = await loraSizes(files.loras)
        const largest = Math.max(0, ...(await loraSizes(files.oneLoraOf ?? [])))
        if (models.length) needBytes = Math.max(...models) + loras.reduce((a, b) => a + b, 0) + largest
      } catch {
        needBytes = null
      }
    }
    const tight = needBytes !== null && freeBytes !== null && needBytes > freeBytes * RAM_WARN_SHARE
    return {
      needBytes,
      freeBytes,
      issue: tight
        ? {
            level: 'confirm',
            code: GRID_MEMORY_CODE,
            message: `The second server may need about ${gib(needBytes as number)} GiB of memory and only ${gib(freeBytes as number)} GiB is free. The sweep may run slowly or fail.`
          }
        : null
    }
  }

  /** The start checks of the first server, on the second one's settings, plus memory. Starts nothing. */
  async check(card: GridCard, files: SecondServerFiles): Promise<{ issues: GridTwoGpuIssue[]; port: number | null; memory: { needBytes: number | null; freeBytes: number | null } }> {
    // A leftover of an earlier session is being stopped: without this wait it would be shown as another server on the card.
    await this.stale
    const { settings, firstPort } = this.settingsFor(card)
    const gpus = await this.d.listGpus().catch(() => [] as GpuInfo[])
    // Both servers of the app are left out of the look for other servers (the second one runs when a check is made during a sweep).
    const held = this.port
    const reserved = held === null ? [firstPort] : [firstPort, held]
    const scan = this.d.scanPorts
    const report = await runPreflight({
      settings,
      listGpus: async () => gpus,
      probe: async (url) => (held !== null && portOf(url) === held ? null : this.d.probe(url, gpus, 1000)),
      ownRunning: false,
      ownPort: firstPort,
      reservedPorts: reserved,
      isFile: this.d.isFile,
      ...(scan ? { scanPorts: (start: number) => scan(start, reserved) } : {})
    })
    const issues: GridTwoGpuIssue[] = report.issues.map((i) =>
      i.code === 'gpu-changed'
        ? { ...i, message: `GPU ${card.index} is not the ${card.name} any more. Turn "Use both cards" off and on again to choose the second card.` }
        : { level: i.level, code: i.code, message: i.message }
    )
    const user = this.d.gpuHeldByApp?.(card.index) ?? null
    if (user) issues.push({ level: 'block', code: 'gpu-in-use-by-app', message: `${user} is using the ${card.name}. Wait for it to finish or cancel it first.` })
    const { issue, ...memory } = await this.memory(files)
    if (issue) issues.push(issue)
    return { issues, port: report.port, memory }
  }

  // ---------------------------------------------------------------- start and stop

  /** Take this before anything is awaited: a release() or dispose() after it cancels the start. */
  begin(): number {
    return this.server.beginStart()
  }

  /**
   * Checks, starts and waits until the second server answers. Rejects with a BusyError while the last one is not known to be
   * gone, and with a TargetError when the card, the settings or the start itself is the problem. The caller calls release()
   * after it, also when this rejects.
   */
  async start(o: SecondServerStart): Promise<{ url: string; version: string | null }> {
    if (this.closed) throw new Error('The app is closing.')
    if (this.releasing || this.card || !this.server.isConfirmedStopped()) throw new BusyError(SECOND_STOPPING)
    const live = (): void => {
      if (this.closed) throw new Error('The app is closing.')
      if (o.ticket !== this.server.beginStart()) throw new Error(GRID_START_CANCELLED)
    }
    live()
    this.card = o.card
    const { issues, port, memory } = await this.check(o.card, o.files)
    live()
    const blocks = issues.filter((i) => i.level === 'block')
    if (blocks.length) throw new TargetError(blocks.map((i) => i.message).join(' '))
    const open = issues.filter((i) => i.level === 'confirm' && !o.confirmed.includes(i.code))
    if (open.length) throw new TargetError(`Confirm first: ${open.map((i) => i.message).join(' ')}`)
    if (port === null) throw new TargetError('No free port was found for the second server.')

    // Read again: the checks took a moment, and the first server may have been restarted with other settings meanwhile.
    const { settings, firstPort, input } = this.settingsFor(o.card)
    if (settings.device.kind === 'gpu' && settings.device.index === this.firstCard()?.index) throw new TargetError('The second card is the one the own server uses.')
    if (port === firstPort) throw new TargetError('The port of the second server was taken meanwhile. Try again.')
    this.derived = settings
    this.input = input
    this.port = port
    o.onStarting?.()
    const now = this.d.now ?? Date.now
    const began = now()
    const st = await this.server.start(port, o.ticket, settings)
    // After the start: a new start begins a new log.
    if (memory.freeBytes !== null) this.server.note(`${gib(memory.freeBytes)} GiB of memory was free when the second server on ${o.card.name} was started.`)
    live()
    if (st.status !== 'running' || !st.url) throw new TargetError(`The second server on ${o.card.name} could not be started: ${st.error ?? 'it stopped.'}`)
    this.server.note(`The second server was ready after ${Math.round((now() - began) / 100) / 10} s.`)
    const version = (await this.d.probe(st.url, [], 10_000).catch(() => null))?.version ?? null
    live()
    return { url: st.url, version }
  }

  /**
   * Stops the second server and resolves once its process is known to be gone; a stop that could not be confirmed is tried
   * again until it is (or the app closes). A start in flight is cancelled at once.
   */
  release(): Promise<void> {
    this.releasing ??= this.releaseInner().finally(() => {
      this.releasing = null
    })
    return this.releasing
  }

  private async releaseInner(): Promise<void> {
    await this.server.stop().catch(() => undefined)
    while (!(await this.server.confirmStopped().catch(() => false))) {
      if (this.closed) return
      await new Promise((r) => setTimeout(r, this.d.retryMs ?? 10_000))
      if (this.closed) return
    }
    this.card = null
    this.port = null
  }

  /** App start: stops a second server an earlier session left behind, by the rules for a leftover. Starts nothing. */
  cleanStale(settings: OwnServerSettings): Promise<void> {
    if (!isUsableFolderPath(settings.baseDir)) return Promise.resolve()
    this.stale = this.server.cleanStale({ ...settings, baseDir: `${baseDirOf(settings)}-2` })
    return this.stale
  }

  /** App quit: no start after this; a running or starting server is stopped. */
  async dispose(): Promise<void> {
    this.closed = true
    await this.server.dispose()
  }
}
