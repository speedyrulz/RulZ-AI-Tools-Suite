// Puts the parts of src/main/remote together for index.ts. Nothing here starts or ends billing by itself; the rental
// manager does, when the window asks or a limit is reached (docs/vast-design.md, section 2).
import { join } from 'node:path'
import { isRemoteModelId, NINFER_TAG, ninferArtifactOf, type RemoteGpu, type RemoteHost, type RemoteState } from '@shared/remote'
import type { AdapterEntry, LoadConfig, LoadedInstance, MemoryEstimate, ModelEntry, SidecarFile } from '@shared/types'
import type { NinferCapacityReport } from '../engine/instances'
import type { RemoteLauncher } from '../engine/serverHandle'
import { estimateMemory } from '../models/estimate'
import { parseLoadConfig } from '../settings/schema'
import { writeJsonAtomic } from '../util/jsonFile'
import type { RentalDirectory } from './contract'
import { remoteHandlers, type RemoteHandlers } from './ipc'
import { readHfArchitecture } from './hfArch'
import { archSourceKey, hfUrl, RemoteModelStore, slugOf, toModelEntry, type RemoteModelInput } from './models'
import { SshRentalOps } from './ops'
import { createRemoteLauncher } from './remoteServer'
import { RentalManager } from './rentals'
import { readTextFile, SecretStore } from './secrets'
import { ninferQualityScript, parseQuality, QUALITY_TIMEOUT_SECONDS } from './scripts'
import { marker, SshRunner, sshKeyInfo } from './ssh'
import { readMachines } from './ignoredMachines'
import { VastApi } from './vastApi'

const MiB = 1024 * 1024
/** A rental's RAM is not read; enough that the estimate only judges its GPUs. */
const ASSUMED_RAM = 64 * 1024 * MiB
const MODELS_RETRY_MS = 10_000

export interface RemoteServiceDeps {
  userData: string
  homedir: string
  env: Record<string, string | undefined>
  /** Electron's safeStorage. */
  safeStorage: { isEncryptionAvailable(): boolean; encryptString(text: string): Buffer; decryptString(data: Buffer): string }
  getLocalModel: (id: string) => ModelEntry | undefined
  getAdapter: (id: string) => AdapterEntry | undefined
  getDefaults: (modelId: string) => LoadConfig
  /** The load settings of the model's modes (their adapters and draft go to a rental with it); none = no mode has its own. */
  getModeLoads?: (modelId: string) => LoadConfig[]
  draftFor: (model: ModelEntry, cfg: LoadConfig) => SidecarFile | undefined
  adapterBytes: (cfg: LoadConfig) => number
  /** Build number of this PC's llama-server; null = unknown. */
  localEngineBuild: () => Promise<number | null>
  /** InstanceManager's, read when called (it is made after this service). */
  loadOn: (host: RemoteHost, modelId: string, config: LoadConfig | null) => Promise<LoadedInstance>
  isLoaded: (modelId: string) => boolean
  /** Whether a model is loaded (or loading) on a rental. */
  isLoadedOn?: (rentalId: number) => boolean
  /**
   * The model gate for a load from the window `owner` (src/main/gateIpc.ts, guardLoad): throws who holds the model when
   * a job holds it and `gateToken` is not that job's token from that window; outside any job it holds the gate itself
   * until `run` has settled. A rental is a local model, so its loads are gated like this PC's. Absent: `run` runs as
   * it is (tests of other parts).
   */
  guardLoad?: <T>(owner: number, gateToken: unknown, run: () => Promise<T>) => Promise<T>
  forgetDefaults: (modelId: string) => unknown
  /** Ends every use of a rental cleanly before it stops. */
  onStopping: (rentalId: number) => Promise<void>
  onChange: (state: RemoteState) => void
  /** The remote models changed: the model list has to be sent again. */
  onModels: () => void
  /** For reading a Hugging Face model's architecture; default is the global fetch. */
  fetch?: typeof fetch
}

type Channel = keyof RemoteHandlers | 'remote:load' | 'remote:estimate' | 'remote:saveModel' | 'remote:deleteModel' | 'remote:ninferQuality' | 'remote:forgetHostKey'

export interface RemoteService {
  rentals: RentalManager
  launcher: RemoteLauncher
  /** The remote models as list entries. */
  models: () => ModelEntry[]
  /** The host of a load on a rental; throws a sentence when it is not one of ours or not running. */
  host: (rentalId: number) => RemoteHost
  /** 'remote:*' channels for the window. */
  handlers: Record<Channel, (...args: never[]) => unknown>
  load: () => Promise<void>
  /** An error's text without any key or token. */
  scrub: (err: unknown) => string
  /** The Hugging Face token (saved in the app or from the environment), or null. */
  hfToken: () => Promise<string | null>
  /** Keeps what a NInfer load said about its room for context with the model (InstanceManager's onNinferCapacity). */
  recordCapacity: (report: NinferCapacityReport) => Promise<void>
}

export function createRemoteService(deps: RemoteServiceDeps): RemoteService {
  const secrets = new SecretStore({
    available: () => deps.safeStorage.isEncryptionAvailable(),
    encrypt: (t) => deps.safeStorage.encryptString(t),
    decrypt: (d) => deps.safeStorage.decryptString(d),
    readFile: readTextFile,
    writeFile: (p, data) => writeJsonAtomic(p, data),
    env: deps.env,
    homedir: deps.homedir,
    join,
    filePath: join(deps.userData, 'remote-secrets.json')
  })
  const store = new RemoteModelStore(join(deps.userData, 'remote-models.json'))
  // Hugging Face models whose architecture was looked up (or is being) in this run, by id and file: tried once each.
  const archTried = new Set<string>()
  /**
   * Reads the architecture of a Hugging Face model from the start of its file and stores it. Never throws: a model whose
   * file cannot be read (offline, gated without a token, not a GGUF) just stays without one.
   */
  const readArch = async (id: string, again = false): Promise<void> => {
    const def = store.get(id)
    if (!def || def.source.kind !== 'hf' || def.arch || def.engine === 'ninfer') return
    const key = archSourceKey(def.source)
    if (archTried.has(id + key) && !again) return
    archTried.add(id + key)
    try {
      const token = (await secrets.hfToken())?.value ?? null
      const arch = await readHfArchitecture(hfUrl(def.source, def.source.file), { token, fetch: deps.fetch })
      if (await store.setArch(id, key, arch)) changed()
    } catch (err) {
      console.warn(`Could not read the architecture of ${id}: ${secrets.scrub(err instanceof Error ? err.message : String(err))}`)
    }
  }
  const entry = (id: string): ModelEntry | undefined => {
    const def = store.get(id)
    return def ? toModelEntry(def, deps.getLocalModel) : undefined
  }

  // The manager and the ssh side know each other: the manager answers the directory, the ssh side does its work.
  let rentals: RentalManager | null = null
  const directory: RentalDirectory = {
    info: (id) => rentals?.info(id) ?? null,
    use: (id, what, by) => rentals?.use(id, what, by) ?? (() => undefined),
    note: (id, line) => rentals?.note(id, line)
  }
  const ssh = new SshRunner({ directory, knownHostsDir: join(deps.userData, 'ssh') })
  const ops = new SshRentalOps({
    directory,
    secrets,
    ssh,
    models: store,
    getModel: deps.getLocalModel,
    getAdapter: deps.getAdapter,
    getDefaults: deps.getDefaults,
    getModeLoads: deps.getModeLoads
  })
  const manager = new RentalManager({
    api: new VastApi({ key: async () => (await secrets.vastKey())?.value ?? null, ignored: () => readMachines() }),
    ops,
    secrets,
    statePath: join(deps.userData, 'remote.json'),
    models: store,
    localEngineBuild: deps.localEngineBuild,
    sshKey: async () => {
      const k = sshKeyInfo(deps.homedir)
      return { available: k.available, publicKeyPath: k.publicKeyPath, publicKey: k.publicKey || null, ...(k.error ? { error: k.error } : {}) }
    },
    onChange: deps.onChange,
    onStopping: deps.onStopping
  })
  rentals = manager

  const estimate = (model: ModelEntry, cfg: LoadConfig, gpus: RemoteGpu[]): MemoryEstimate | null => {
    if (!gpus.length || !model.sizeBytes) return null
    const all = gpus.map((g) => ({ index: g.index, name: g.name, totalBytes: g.totalMiB * MiB, freeBytes: Math.max(0, g.totalMiB - g.usedMiB) * MiB }))
    return estimateMemory(
      { ...model, draft: deps.draftFor(model, cfg) },
      // A rental always uses its own GPUs; this PC's choice of GPU says nothing there, and "fill one GPU first" is worked out
      // from this PC's free memory, so it means Auto on a rental. Rentals never pass the engine options.
      { ...cfg, moeCache: false, splitMode: cfg.splitMode === 'single' || cfg.splitMode === 'fill' ? 'auto' : cfg.splitMode },
      { vramBytes: all.reduce((n, g) => n + g.freeBytes, 0), ramBytes: ASSUMED_RAM, gpus: all },
      deps.adapterBytes(cfg)
    )
  }

  const launcher = createRemoteLauncher({
    ssh,
    directory,
    getDef: (id) => store.get(id),
    getModel: deps.getLocalModel,
    getAdapter: deps.getAdapter,
    getDefaults: deps.getDefaults,
    getModeLoads: deps.getModeLoads,
    draftFor: deps.draftFor,
    estimate
  })

  /** Rentals where a quality check runs: no load starts there meanwhile, and no second check. */
  const checking = new Set<number>()
  // Every load on a rental asks this first (the window's and a batch run's).
  const host = (rentalId: number): RemoteHost => {
    const info = manager.info(rentalId)
    if (!info) throw new Error('That instance is not in your list on the vast.ai page.')
    if (!info.running) throw new Error(`${info.label || `Instance ${rentalId}`} is not running. Start it on the vast.ai page first.`)
    if (checking.has(rentalId)) throw new Error('A quality check is running on this instance. Load the model when it is done.')
    return { kind: 'vast', rentalId, label: info.label || `Instance ${rentalId}` }
  }
  const remoteModel = (modelId: unknown): ModelEntry => {
    const m = typeof modelId === 'string' && isRemoteModelId(modelId) ? entry(modelId) : undefined
    if (!m) throw new Error('That remote model is not saved any more.')
    return m
  }
  const gpuOf = (rentalId: number): string => manager.state().rentals.find((x) => x.id === rentalId)?.gpuName?.trim() || 'unknown GPU'

  const changed = (): RemoteState => {
    deps.onModels()
    const state = manager.state()
    deps.onChange(state)
    return state
  }

  /** Reads the saved models. A locked file is read again every few seconds, so it never keeps the rentals from being watched. */
  const loadModels = async (retry: boolean): Promise<void> => {
    try {
      await store.load()
    } catch (err) {
      if (!retry) console.error('Could not read remote-models.json:', err)
      setTimeout(() => void loadModels(true), MODELS_RETRY_MS).unref()
      return
    }
    for (const d of store.list()) if (d.source.kind === 'hf' && !d.arch) void readArch(d.id)
    if (retry) changed()
  }

  return {
    rentals: manager,
    launcher,
    models: () => store.list().map((d) => toModelEntry(d, deps.getLocalModel)),
    host,
    scrub: (err) => secrets.scrub(err instanceof Error ? err.message : String(err)),
    hfToken: async () => (await secrets.hfToken())?.value ?? null,
    handlers: {
      ...remoteHandlers(manager),
      // `owner`: the window that asked (index.ts passes it from the IPC event, never from the page).
      'remote:load': async (rentalId: number, modelId: string, config: LoadConfig | null, gateToken?: string, owner = 0) => {
        const run = async (): Promise<LoadedInstance> => {
          const model = remoteModel(modelId)
          const where = host(rentalId)
          // Loading takes minutes and no request runs meanwhile: without this the idle limit could fall into it.
          const release = manager.use(rentalId, 'loading a model', 'window')
          try {
            return await deps.loadOn(where, model.id, config ? parseLoadConfig(config) : null)
          } finally {
            release()
          }
        }
        // While another job holds the model, nothing about this load is looked at or started.
        return deps.guardLoad ? deps.guardLoad(owner, gateToken, run) : run()
      },
      'remote:estimate': (rentalId: number, modelId: string, config: LoadConfig) => {
        const model = remoteModel(modelId)
        const r = manager.state().rentals.find((x) => x.id === rentalId)
        return r ? estimate(model, parseLoadConfig(config), r.gpus) : null
      },
      'remote:saveModel': async (def: RemoteModelInput) => {
        const saved = await store.save(def)
        // In the background: a slow or refused read must not hold up the save. It reads again when the file changed.
        if (saved.source.kind === 'hf' && !saved.arch) void readArch(saved.id, true)
        return changed()
      },
      'remote:ninferQuality': async (rentalId: number, modelId: string) => {
        const def = typeof modelId === 'string' && isRemoteModelId(modelId) ? store.get(modelId) : undefined
        if (!def) throw new Error('That remote model is not saved any more.')
        if (typeof rentalId !== 'number' || !Number.isSafeInteger(rentalId) || rentalId <= 0) throw new Error('That instance is not valid.')
        const artifact = ninferArtifactOf(def.source)
        if (def.engine !== 'ninfer' || !artifact) throw new Error('The quality check is for NInfer models only.')
        if (checking.has(rentalId)) throw new Error('A quality check is already running on this instance.')
        host(rentalId)
        const rental = manager.state().rentals.find((x) => x.id === rentalId)
        if (rental?.models.find((m) => m.modelId === def.id)?.state !== 'ready') throw new Error(`Set ${def.name} up on this instance first.`)
        if (deps.isLoadedOn?.(rentalId)) throw new Error('Eject the models loaded on this instance first: the check needs the whole GPU.')
        checking.add(rentalId)
        // It runs for minutes with nothing else going on: without this the idle limit could stop the instance under it.
        const release = manager.use(rentalId, 'quality check', 'window')
        const startedAt = Date.now()
        try {
          manager.note(rentalId, `Quality check of ${def.name} started.`)
          const res = await ssh.run(rentalId, ninferQualityScript({ tag: NINFER_TAG, slug: slugOf(def.id), file: artifact.file }), { timeoutMs: (QUALITY_TIMEOUT_SECONDS + 300) * 1000 })
          const q = parseQuality(res.stdout)
          if (res.code !== 0 || !q) {
            const tail = Buffer.from(marker(res.stdout, 'LOG') ?? '', 'base64').toString('utf8').trim().split(/\r?\n/).slice(-3).join(' | ')
            const why = marker(res.stdout, 'ERR') ?? `The check gave no result (exit ${res.code}).`
            manager.note(rentalId, `Quality check failed: ${why}${tail ? ` ${tail}` : ''}`)
            throw new Error(why)
          }
          await store.addQuality(def.id, { gpu: gpuOf(rentalId), perplexity: q.perplexity, scoredTokens: q.scoredTokens, seconds: Math.max(1, Math.round((Date.now() - startedAt) / 1000)), at: Date.now() })
          manager.note(rentalId, `Quality check of ${def.name}: perplexity ${q.perplexity} over ${q.scoredTokens} tokens (${q.seconds} s on the instance).`)
        } finally {
          release()
          checking.delete(rentalId)
        }
        return changed()
      },
      'remote:forgetHostKey': (rentalId: number) => {
        if (!manager.info(rentalId)) throw new Error('That instance is not in your list on the vast.ai page.')
        ssh.forgetHostKey(rentalId)
        manager.note(rentalId, 'Its ssh host key was forgotten; the key it shows next is accepted.')
        return manager.reconnect(rentalId)
      },
      'remote:deleteModel': async (modelId: string) => {
        const model = remoteModel(modelId)
        if (deps.isLoaded(model.id)) throw new Error('Eject the model before deleting it.')
        await store.delete(model.id)
        await deps.forgetDefaults(model.id)
        return changed()
      }
    } as RemoteService['handlers'],
    recordCapacity: async (r) => {
      try {
        if (await store.addCapacity(r.modelId, { gpu: gpuOf(r.host.rentalId), kv: r.kv, vision: r.vision, draft: r.draft, parallel: r.parallel, maxContext: r.maxContext, tokens: r.tokens, at: Date.now() })) deps.onModels()
      } catch (err) {
        console.warn(`Could not keep the context room of ${r.modelId}: ${(err as Error).message}`)
      }
    },
    load: async () => {
      // The manager first notes that its list is not read yet, so nothing saves over it meanwhile.
      const rentalsRead = manager.load()
      await loadModels(false)
      await rentalsRead
      manager.startTicking()
    }
  }
}
