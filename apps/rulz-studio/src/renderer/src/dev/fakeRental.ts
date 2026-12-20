import {
  DEFAULT_RENTAL_LIMITS,
  RENTAL_GPUS,
  RENTAL_MAX_DOLLARS,
  RENTAL_MAX_HOURS,
  type FavoriteMachine,
  type IgnoredMachine,
  type MachineLists,
  type MarkMachineRequest,
  type RentRequest,
  type RentalApi,
  type RentalChoice,
  type RentalChoiceInfo,
  type RentalEstimate,
  type RentalLimits,
  type RentalOffer,
  type RentalOfferFilter,
  type RentalOfferSearch,
  type RentalState,
  type RentalView
} from '@shared/rental'
import type { ServerConfig } from '@shared/types'

// The rental side of the fake StudioApi: invented offers, models and a rental that can be put in every phase. Used by the
// tests and by the page in a plain browser (open it with ?rental=ready, installing, ask, stopped, unresolved, none ...).
// No key is kept: what the page sends is only counted, and the tests can read it from `received`.

export const RENTAL_SCENARIOS = ['none', 'starting', 'installing', 'downloading', 'ready', 'lost', 'ask', 'ask-missing', 'ending', 'stopped', 'settling', 'unresolved', 'gone'] as const
export type RentalScenario = (typeof RENTAL_SCENARIOS)[number]

export const FAKE_RENTAL_LABEL = 'rulz-studio-3f9a1c2e'
export const FAKE_RENTAL_SERVER_ID = `rental:${FAKE_RENTAL_LABEL}`

const GB = 1e9

const file = (key: string, gb: number, gated = false): RentalChoiceInfo['files'][number] => ({ key, bytes: gb * GB, gated })

function makeChoices(): RentalChoiceInfo[] {
  const shared = [file('text_encoders/example-krea2-te.safetensors', 9), file('vae/example-krea2-vae.safetensors', 0.3)]
  return [
    {
      recipeId: 'krea2-turbo-t2i',
      variantId: 'int8',
      label: 'Krea 2 Turbo, int8',
      bytes: 24.3 * GB,
      files: [file('diffusion_models/krea2/example-krea2-turbo-int8.safetensors', 15), ...shared],
      unavailable: null
    },
    {
      recipeId: 'krea2-turbo-t2i',
      variantId: 'nvfp4',
      label: 'Krea 2 Turbo, nvfp4',
      bytes: 17.3 * GB,
      files: [file('diffusion_models/krea2/example-krea2-turbo-nvfp4.safetensors', 8), ...shared],
      unavailable: null
    },
    {
      recipeId: 'ideogram-4.6-t2i',
      variantId: 'base',
      label: 'Ideogram 4.6',
      bytes: 31 * GB,
      files: [file('diffusion_models/ideogram/example-ideogram.safetensors', 31, true)],
      unavailable: null
    },
    {
      recipeId: 'qwen21-turbo-t2i',
      variantId: 'turbo',
      label: 'Qwen-Image 2.1 Turbo',
      bytes: 41 * GB,
      files: [file('diffusion_models/qwen21/example-qwen21-turbo.safetensors', 41)],
      unavailable: null
    },
    {
      recipeId: 'moss-image-t2i',
      variantId: 'base',
      label: 'MOSS Image',
      bytes: 12 * GB,
      files: [file('diffusion_models/moss/example-moss.safetensors', 12)],
      unavailable: 'A rental cannot get example-moss.safetensors.'
    }
  ]
}

function offer(id: number, machineId: number, gpu: string, dph: number, extra: Partial<RentalOffer> = {}): RentalOffer {
  return {
    id,
    machineId,
    hostId: 9000 + machineId,
    gpuName: gpu,
    gpuRamMiB: gpu.includes('5090') ? 32768 : 16303,
    cpuCores: 16,
    ramMB: 64_000,
    hostRamMB: 257_000,
    dollarsPerHour: dph,
    storageDollarsPerHour: 0.03,
    dlperf: 40,
    reliability: 0.991,
    inetDownMbps: 1800,
    inetUpMbps: 900,
    downloadPerGb: 0,
    uploadPerGb: 0,
    cudaVersion: 13.2,
    geolocation: 'Poland, PL',
    maxDays: 30,
    ...extra
  }
}

export function fakeOffers(): RentalOffer[] {
  return [
    offer(7001, 11001, 'RTX 5070 Ti', 0.267, { favorite: true, geolocation: 'Sweden, SE', inetDownMbps: 2400 }),
    offer(7002, 11002, 'RTX 5060 Ti', 0.2134, { reliability: 0.982, inetDownMbps: 760, downloadPerGb: 0.002 }),
    offer(7003, 11003, 'RTX 5080', 0.4189, { geolocation: 'Germany, DE', inetDownMbps: 3100 }),
    offer(7004, 11004, 'RTX 5090', 0.7421, { geolocation: 'United States, US', inetDownMbps: 1200, downloadPerGb: 0.005 }),
    offer(7005, 11005, 'RTX 5080', 0.4417, { geolocation: 'France, FR', reliability: 0.999 }),
    offer(7006, 0, 'RTX 5070 Ti', 0.3, { geolocation: 'Canada, CA', storageDollarsPerHour: null })
  ]
}

const IGNORED_OFFER = (): RentalOffer => offer(7099, 11099, 'RTX 5080', 0.35, { geolocation: 'Brazil, BR', inetDownMbps: 1500 })

export interface FakeRentalState {
  keys: { vastKeySet: boolean; hfTokenSet: boolean }
  ssh: RentalState['ssh']
  credit: number | null
  rental: RentalView | null
  notice: string | null
  choices: RentalChoiceInfo[]
  offers: RentalOffer[]
  /** Machines the user ignored: their offers come back as `hidden`. */
  ignored: IgnoredMachine[]
  favorites: FavoriteMachine[]
  ignoreError: string | null
  log: string[]
  /** Jobs open on the rental and results not on this PC: they make stop and destroy ask "anyway". */
  openJobs: number
  missingResults: number
  /** A sentence: the next call of that name throws it. */
  fail: Partial<Record<string, string>>
  /** The names of the calls made (no argument that could be a secret). */
  calls: string[]
  /** What the page sent, for the tests: the keys are test strings. */
  received: { vastKeys: string[]; hfTokens: string[] }
  searches: { filter: RentalOfferFilter; choices: RentalChoice[] }[]
  estimates: { offerId: number; choices: RentalChoice[]; limits: RentalLimits }[]
  rents: RentRequest[]
  stops: boolean[]
  destroys: { label: string; force: boolean }[]
  starts: RentalLimits[]
  limitsSet: RentalLimits[]
  added: RentalChoice[][]
}

export interface FakeRentalControls {
  state: FakeRentalState
  /** Puts the rental in a phase, updates the server list and statuses, and sends both events. */
  setScenario(name: RentalScenario): void
  /** Sends the rental event with the state as it is. */
  emit(): void
}

/** What the fake needs from the rest of the fake StudioApi. */
export interface FakeRentalHost {
  /** The server of the rental in the server list (null = none) and whether it answers; sends the servers event. */
  syncServer(server: ServerConfig | null, online: boolean): void
}

function view(name: RentalScenario, choices: RentalChoice[]): RentalView | null {
  if (name === 'none') return null
  const now = Date.now()
  const base: RentalView = {
    label: FAKE_RENTAL_LABEL,
    instanceId: 8123456,
    machineId: 11001,
    gpuName: 'RTX 5070 Ti',
    geolocation: 'Sweden, SE',
    phase: 'ready',
    connected: true,
    step: null,
    error: null,
    canRetry: false,
    hostKeyChanged: false,
    choices,
    dollarsPerHour: 0.267,
    runningDollarsPerHour: 0.267,
    storageDollarsPerHour: 0.03,
    spentDollars: 1.43,
    rentedAt: now - 5.4 * 3_600_000 * 0.1,
    limits: { ...DEFAULT_RENTAL_LIMITS },
    stopsAt: now + 3.2 * 3_600_000,
    selfStopArmed: true,
    ask: null,
    endAction: null
  }
  switch (name) {
    case 'starting':
      return { ...base, instanceId: null, phase: 'starting', connected: false, step: { text: 'vast.ai starts it', bytesDone: null, bytesTotal: null }, spentDollars: 0.02, selfStopArmed: false }
    case 'installing':
      return { ...base, phase: 'installing', connected: false, step: { text: 'Installing PyTorch', bytesDone: 1.1 * GB, bytesTotal: 2.6 * GB }, spentDollars: 0.06, selfStopArmed: false }
    case 'downloading':
      return { ...base, phase: 'downloading', connected: false, step: { text: 'Downloading the models', bytesDone: 31 * GB, bytesTotal: 76.3 * GB }, spentDollars: 0.12 }
    case 'lost':
      return { ...base, connected: false, step: { text: 'Connecting to it again', bytesDone: null, bytesTotal: null }, selfStopArmed: false }
    case 'ask':
      return { ...base, ask: { since: now - 60_000, actsAt: now + 28 * 60_000, action: 'destroy', missing: 0 }, spentDollars: 0.88 }
    case 'ask-missing':
      return { ...base, ask: { since: now - 60_000, actsAt: now + 28 * 60_000, action: 'stop', missing: 2 }, spentDollars: 0.88 }
    case 'ending':
      return { ...base, phase: 'ending', connected: false, endAction: 'stop', step: { text: 'Waiting until vast.ai has stopped it', bytesDone: null, bytesTotal: null }, stopsAt: null, selfStopArmed: false }
    case 'stopped':
      return { ...base, phase: 'stopped', connected: false, dollarsPerHour: 0.03, stopsAt: null, selfStopArmed: false, spentDollars: 0.94 }
    case 'settling':
      return { ...base, instanceId: null, phase: 'settling', connected: false, step: { text: 'Looking for it on your vast.ai account', bytesDone: null, bytesTotal: null }, stopsAt: null, selfStopArmed: false, spentDollars: 0 }
    case 'unresolved':
      return { ...base, instanceId: null, phase: 'unresolved', connected: false, error: `Still no rental named ${FAKE_RENTAL_LABEL} on your account. Look on vast.ai's site, then dismiss this when there is none.`, stopsAt: null, selfStopArmed: false, spentDollars: 0 }
    case 'gone':
      return { ...base, phase: 'stopped', connected: false, gone: true, dollarsPerHour: 0, stopsAt: null, selfStopArmed: false }
    default:
      return base
  }
}

export function createFakeRental(host: FakeRentalHost, initial: RentalScenario = 'none'): { api: RentalApi; controls: FakeRentalControls; subscribe: (cb: (s: RentalState) => void) => () => void } {
  const choicesOf: RentalChoice[] = [{ recipeId: 'krea2-turbo-t2i', variantId: 'int8' }]
  const state: FakeRentalState = {
    keys: { vastKeySet: true, hfTokenSet: false },
    ssh: { available: true, onAccount: true, error: null },
    credit: 12.5,
    rental: null,
    notice: null,
    choices: makeChoices(),
    offers: fakeOffers(),
    ignored: [],
    favorites: [],
    ignoreError: null,
    log: [],
    openJobs: 0,
    missingResults: 0,
    fail: {},
    calls: [],
    received: { vastKeys: [], hfTokens: [] },
    searches: [],
    estimates: [],
    rents: [],
    stops: [],
    destroys: [],
    starts: [],
    limitsSet: [],
    added: []
  }
  state.favorites = [{ machineId: 11001, added: '2026-12-01T10:00:00Z', note: 'fast downloads', app: 'rulz-studio', gpu: 'RTX 5070 Ti', hostId: 20001, dph: 0.267 }]
  state.ignored = [{ machineId: 11099, added: '2026-12-02T10:00:00Z', note: 'slow', app: 'rulz-studio', gpu: 'RTX 5080', hostId: 20099 }]
  state.log = [
    '[12:00:01] Rent sent.',
    '[12:00:09] vast.ai started it.',
    '[12:01:12] ssh answered.',
    '[12:03:44] Install: torch 2.15.0 done.',
    '[12:07:21] Downloads done, ComfyUI answered in 26 s.'
  ]

  const subs = new Set<(s: RentalState) => void>()
  const call = (name: string): void => {
    state.calls.push(name)
    const why = state.fail[name]
    if (why) {
      delete state.fail[name]
      throw new Error(why)
    }
  }
  const snapshot = (): RentalState => structuredClone({ keys: state.keys, ssh: state.ssh, credit: state.credit, rental: state.rental, notice: state.notice })
  const emit = (): void => subs.forEach((cb) => cb(snapshot()))

  /** The rental's server in the list: there while it is ready (also while its connection is made again). */
  function sync(): void {
    const r = state.rental
    if (r && !r.gone && r.phase === 'ready') {
      host.syncServer({ id: FAKE_RENTAL_SERVER_ID, name: `Rental ${r.gpuName}`, url: 'http://127.0.0.1:50123', source: 'rental', enabled: true, machineId: FAKE_RENTAL_SERVER_ID }, r.connected)
    } else host.syncServer(null, false)
  }
  const set = (r: RentalView | null): void => {
    state.rental = r
    sync()
    emit()
  }

  function fileBytes(choices: RentalChoice[]): number {
    const files = new Map<string, number>()
    for (const c of choices) {
      const info = state.choices.find((i) => i.recipeId === c.recipeId && i.variantId === c.variantId)
      for (const f of info?.files ?? []) files.set(f.key, f.bytes)
    }
    return [...files.values()].reduce((a, b) => a + b, 0)
  }

  const lists = (): MachineLists => structuredClone({ ignored: state.ignored, favorites: state.favorites, error: null })
  const mark = (req: MarkMachineRequest): IgnoredMachine => ({ machineId: req.machineId, added: new Date().toISOString(), note: req.note, app: 'rulz-studio', gpu: req.gpu, hostId: req.hostId })
  const needRental = (): RentalView => {
    if (!state.rental) throw new Error('There is no rental.')
    return state.rental
  }

  const api: RentalApi = {
    async state() {
      call('rental.state')
      return snapshot()
    },
    async setVastKey(key) {
      call('rental.setVastKey')
      if (key === '' && state.rental && !state.rental.gone) throw new Error('RulZ Render needs the key to stop the rental. Destroy the rental first, then remove the key.')
      if (key) state.received.vastKeys.push(key)
      state.keys = { ...state.keys, vastKeySet: key !== '' }
      emit()
      return snapshot()
    },
    async setHfToken(token) {
      call('rental.setHfToken')
      if (token) state.received.hfTokens.push(token)
      state.keys = { ...state.keys, hfTokenSet: token !== '' }
      emit()
      return snapshot()
    },
    async addSshKey() {
      call('rental.addSshKey')
      if (!state.ssh.available) throw new Error('There is no ssh key on this PC to add. Make one with ssh-keygen first.')
      state.ssh = { available: true, onAccount: true, error: null }
      emit()
      return snapshot()
    },
    async choices() {
      call('rental.choices')
      return structuredClone(state.choices)
    },
    async searchOffers(filter, choices) {
      call('rental.searchOffers')
      state.searches.push({ filter: structuredClone(filter), choices: structuredClone(choices) })
      const ignoredIds = new Set(state.ignored.map((m) => m.machineId))
      const wanted = filter.gpus.length ? new Set<string>(filter.gpus) : new Set<string>(RENTAL_GPUS)
      const starred = new Set(state.favorites.map((m) => m.machineId))
      const fits = (o: RentalOffer): boolean =>
        wanted.has(o.gpuName) && (filter.maxDollarsPerHour === null || o.dollarsPerHour <= filter.maxDollarsPerHour) && o.reliability >= filter.minReliability && o.inetDownMbps >= filter.minInetDownMbps
      const all = [...state.offers, IGNORED_OFFER()].filter(fits).map((o) => ({ ...o, favorite: starred.has(o.machineId) }))
      const result: RentalOfferSearch = {
        offers: all.filter((o) => !ignoredIds.has(o.machineId)),
        hidden: all.filter((o) => ignoredIds.has(o.machineId)),
        ignoreError: state.ignoreError
      }
      return structuredClone(result)
    },
    async estimate(o, choices, limits) {
      call('rental.estimate')
      state.estimates.push({ offerId: o.id, choices: structuredClone(choices), limits: { ...limits } })
      const bytes = fileBytes(choices)
      const fee = o.downloadPerGb === null ? null : ((bytes + 2.6 * GB) / GB) * o.downloadPerGb
      const speed = Math.min(((o.inetDownMbps * 1e6) / 8) * 0.6, 350e6)
      const setup = 1 + Math.max(3, bytes / speed / 60)
      const stopsAfter = Math.min(limits.hours, (limits.dollars - (fee ?? 0)) / o.dollarsPerHour)
      const est: RentalEstimate = {
        diskGb: Math.ceil(bytes / GB + 20),
        downloadBytes: bytes,
        downloadDollars: fee,
        setupMinutes: setup,
        firstHourDollars: o.dollarsPerHour * (1 + setup / 60) + (fee ?? 0),
        stopsAfterHours: Math.max(0, stopsAfter)
      }
      return est
    },
    async rent(req) {
      call('rental.rent')
      state.rents.push(structuredClone(req))
      if (state.rental && !state.rental.gone) throw new Error('There is a rental already. RulZ Render keeps one at a time: destroy it before renting another. Nothing was rented.')
      const o = state.offers.find((x) => x.id === req.offerId)
      if (!o) throw new Error('That offer is not there any more, or no longer fits the filter. Nothing was rented. Search again.')
      if (o.dollarsPerHour > req.shownDollarsPerHour * 1.000001) {
        throw new Error(`The price rose from $${req.shownDollarsPerHour.toFixed(3)} to $${o.dollarsPerHour.toFixed(3)} per hour. Nothing was rented. Search again to see the prices of now.`)
      }
      const r = view('starting', req.choices) as RentalView
      set({ ...r, gpuName: o.gpuName, machineId: o.machineId, geolocation: o.geolocation, runningDollarsPerHour: o.dollarsPerHour, dollarsPerHour: o.dollarsPerHour, limits: { ...req.limits }, spentDollars: 0 })
      return snapshot()
    },
    async checkRent() {
      call('rental.checkRent')
      return snapshot()
    },
    async dismissRent() {
      call('rental.dismissRent')
      set(null)
      return snapshot()
    },
    async addChoices(choices) {
      call('rental.addChoices')
      const r = needRental()
      if (r.phase !== 'ready') throw new Error('Models can be added once the rental is ready.')
      state.added.push(structuredClone(choices))
      set({ ...r, choices: [...r.choices, ...choices.filter((c) => !r.choices.some((x) => x.recipeId === c.recipeId && x.variantId === c.variantId))] })
      return snapshot()
    },
    async retrySetup() {
      call('rental.retrySetup')
      const r = needRental()
      set({ ...r, canRetry: false, error: null })
      return snapshot()
    },
    async forgetHostKey() {
      call('rental.forgetHostKey')
      const r = needRental()
      set({ ...r, hostKeyChanged: false })
      return snapshot()
    },
    async start(limits) {
      call('rental.start')
      state.starts.push({ ...limits })
      const r = needRental()
      if (r.phase !== 'stopped' || r.gone) throw new Error('Only a stopped rental can be started.')
      set({ ...(view('starting', r.choices) as RentalView), limits: { ...limits } })
      return snapshot()
    },
    async stop(force) {
      call('rental.stop')
      state.stops.push(force)
      const r = needRental()
      if (!force && state.openJobs > 0) throw new Error(`${state.openJobs === 1 ? 'A job is' : `${state.openJobs} jobs are`} still open on the rental. Stop it anyway and ${state.openJobs === 1 ? 'it fails' : 'they fail'}.`)
      set({ ...r, phase: 'stopped', connected: false, dollarsPerHour: r.storageDollarsPerHour ?? 0, stopsAt: null, selfStopArmed: false, ask: null })
      return snapshot()
    },
    async destroy(label, force) {
      call('rental.destroy')
      state.destroys.push({ label, force })
      const r = needRental()
      if (label !== r.label) throw new Error('This is not the rental that was confirmed, so nothing was destroyed.')
      if (!force && state.openJobs > 0) throw new Error(`${state.openJobs === 1 ? 'A job is' : `${state.openJobs} jobs are`} still open on the rental. Destroy it anyway and ${state.openJobs === 1 ? 'it fails' : 'they fail'}.`)
      if (!force && state.missingResults > 0) {
        throw new Error(`${state.missingResults === 1 ? 'A result is' : `${state.missingResults} results are`} not safely on this PC yet. Destroy it anyway and ${state.missingResults === 1 ? 'it is' : 'they are'} lost.`)
      }
      state.notice = 'The rental was destroyed.'
      set(null)
      return snapshot()
    },
    async keepOneHour() {
      call('rental.keepOneHour')
      const r = needRental()
      set({ ...r, ask: null, stopsAt: Math.max(r.stopsAt ?? 0, Date.now() + 3_600_000) })
      return snapshot()
    },
    async setLimits(limits) {
      call('rental.setLimits')
      if (!(limits.hours > 0 && limits.hours <= RENTAL_MAX_HOURS)) throw new Error(`The hours must be between a quarter of an hour and ${RENTAL_MAX_HOURS}.`)
      if (!(limits.dollars >= 0.1 && limits.dollars <= RENTAL_MAX_DOLLARS)) throw new Error(`The dollars must be between $0.10 and $${RENTAL_MAX_DOLLARS}.`)
      state.limitsSet.push({ ...limits })
      const r = needRental()
      set({ ...r, limits: { ...limits }, stopsAt: Date.now() + limits.hours * 3_600_000 })
      return snapshot()
    },
    async log() {
      call('rental.log')
      return [...state.log]
    },
    async machines() {
      call('rental.machines')
      return lists()
    },
    async ignoreMachine(req) {
      call('rental.ignoreMachine')
      state.ignored = [...state.ignored.filter((m) => m.machineId !== req.machineId), mark(req)]
      return lists()
    },
    async unignoreMachine(machineId) {
      call('rental.unignoreMachine')
      state.ignored = state.ignored.filter((m) => m.machineId !== machineId)
      return lists()
    },
    async favoriteMachine(req) {
      call('rental.favoriteMachine')
      state.favorites = [...state.favorites.filter((m) => m.machineId !== req.machineId), { ...mark(req), dph: req.dph }]
      return lists()
    },
    async unfavoriteMachine(machineId) {
      call('rental.unfavoriteMachine')
      state.favorites = state.favorites.filter((m) => m.machineId !== machineId)
      return lists()
    }
  }

  const controls: FakeRentalControls = {
    state,
    setScenario(name) {
      state.openJobs = 0
      state.missingResults = name === 'ask-missing' ? 2 : 0
      set(view(name, choicesOf))
    },
    emit
  }
  // the first scenario: nothing listens yet, but the server list is put right
  if (initial !== 'none') controls.setScenario(initial)

  return {
    api,
    controls,
    subscribe(cb) {
      subs.add(cb)
      return () => void subs.delete(cb)
    }
  }
}
