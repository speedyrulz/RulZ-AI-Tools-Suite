import { contextBridge, ipcRenderer } from 'electron'
import type { StudioApi } from '@shared/ipc'

const call =
  <T>(channel: string) =>
  (...args: unknown[]): Promise<T> =>
    ipcRenderer.invoke(`studio:${channel}`, ...args) as Promise<T>

function subscribe<T>(name: string, cb: (payload: T) => void): () => void {
  const channel = `studio:event.${name}`
  const wrapped = (_e: Electron.IpcRendererEvent, payload: unknown): void => cb(payload as T)
  ipcRenderer.on(channel, wrapped)
  return () => {
    ipcRenderer.removeListener(channel, wrapped)
  }
}

const api: StudioApi = {
  servers: {
    list: call('servers.list'),
    status: call('servers.status'),
    refresh: call('servers.refresh'),
    addManual: call('servers.addManual'),
    removeManual: call('servers.removeManual'),
    setEnabled: call('servers.setEnabled'),
    openPage: call('servers.openPage'),
    setComfyFolder: call('servers.setComfyFolder')
  },
  modelsCheck: { run: call('modelsCheck.run'), openFolder: call('modelsCheck.openFolder') },
  recipes: { list: call('recipes.list'), check: call('recipes.check') },
  models: { list: call('models.list'), loras: call('models.loras'), rescan: call('models.rescan'), setTriggers: call('models.setTriggers') },
  queue: {
    submit: call('queue.submit'),
    submitList: call('queue.submitList'),
    list: call('queue.list'),
    cancel: call('queue.cancel'),
    cancelBatch: call('queue.cancelBatch'),
    cancelAll: call('queue.cancelAll'),
    retry: call('queue.retry'),
    freeMemory: call('queue.freeMemory'),
    clearFinished: call('queue.clearFinished')
  },
  library: {
    query: call('library.query'),
    get: call('library.get'),
    setRating: call('library.setRating'),
    setTags: call('library.setTags'),
    trash: call('library.trash'),
    reveal: call('library.reveal'),
    // No IPC: the main process serves studio-media://item/<id> (see index.ts).
    mediaUrl: (id, thumb) => `studio-media://item/${encodeURIComponent(id)}${thumb ? '?thumb=1' : ''}`,
    tags: call('library.tags'),
    rebuildIndex: call('library.rebuildIndex')
  },
  inputs: {
    fromItem: call('inputs.fromItem'),
    add: call('inputs.add'),
    pickFile: call('inputs.pickFile'),
    info: call('inputs.info'),
    clipFromItem: call('inputs.clipFromItem'),
    clipInfo: call('inputs.clipInfo'),
    // No IPC: the main process serves studio-media://input/<sha256> and studio-media://clip/<sha256> (see index.ts).
    mediaUrl: (ref) => (ref.startsWith('clip:') ? `studio-media://clip/${ref.slice('clip:'.length)}` : `studio-media://input/${ref.replace(/^input:/, '')}`)
  },
  handoff: {
    targets: call('handoff.targets'),
    imageTournament: call('handoff.imageTournament'),
    tournamentFolder: call('handoff.tournamentFolder'),
    openTournamentFolder: call('handoff.openTournamentFolder'),
    imageGrid: call('handoff.imageGrid'),
    openInComfy: call('handoff.openInComfy')
  },
  tests: {
    run: call('tests.run'),
    preview: call('tests.preview'),
    previewExtend: call('tests.previewExtend'),
    extend: call('tests.extend'),
    list: call('tests.list'),
    saveGrid: call('tests.saveGrid'),
    cancel: call('tests.cancel'),
    remove: call('tests.remove'),
    checkpointGroups: call('tests.checkpointGroups')
  },
  likeness: {
    state: call('likeness.state'),
    downloadModels: call('likeness.downloadModels'),
    people: {
      list: call('likeness.people.list'),
      save: call('likeness.people.save'),
      remove: call('likeness.people.remove'),
      pick: call('likeness.people.pick')
    },
    list: call('likeness.list'),
    get: call('likeness.get'),
    score: call('likeness.score'),
    cancel: call('likeness.cancel'),
    redrawGrid: call('likeness.redrawGrid')
  },
  clipUpscale: {
    state: call('clipUpscale.state'),
    list: call('clipUpscale.list'),
    add: call('clipUpscale.add'),
    cancel: call('clipUpscale.cancel'),
    retry: call('clipUpscale.retry'),
    clearFinished: call('clipUpscale.clearFinished'),
    getSettings: call('clipUpscale.getSettings'),
    setSettings: call('clipUpscale.setSettings')
  },
  promptSets: { list: call('promptSets.list'), save: call('promptSets.save'), remove: call('promptSets.remove') },
  looks: { list: call('looks.list'), save: call('looks.save'), remove: call('looks.remove') },
  wildcards: { list: call('wildcards.list'), save: call('wildcards.save'), remove: call('wildcards.remove') },
  workflows: {
    list: call('workflows.list'),
    open: call('workflows.open'),
    openSnapshot: call('workflows.openSnapshot'),
    saveLayout: call('workflows.saveLayout'),
    run: call('workflows.run')
  },
  promptHelper: { status: call('promptHelper.status'), run: call('promptHelper.run'), cancel: call('promptHelper.cancel') },
  settings: { get: call('settings.get'), set: call('settings.set'), chooseLibraryDir: call('settings.chooseLibraryDir') },
  app: { version: call('app.version'), openExternal: call('app.openExternal') },
  phone: {
    status: call('phone.status'),
    setEnabled: call('phone.setEnabled'),
    pairing: call('phone.pairing'),
    newCode: call('phone.newCode'),
    disconnect: call('phone.disconnect'),
    setPort: call('phone.setPort')
  },
  sendTo: { pending: call('sendTo.pending'), done: call('sendTo.done'), loras: call('sendTo.loras') },
  rental: {
    state: call('rental.state'),
    setVastKey: call('rental.setVastKey'),
    setHfToken: call('rental.setHfToken'),
    addSshKey: call('rental.addSshKey'),
    choices: call('rental.choices'),
    searchOffers: call('rental.searchOffers'),
    estimate: call('rental.estimate'),
    rent: call('rental.rent'),
    checkRent: call('rental.checkRent'),
    dismissRent: call('rental.dismissRent'),
    addChoices: call('rental.addChoices'),
    retrySetup: call('rental.retrySetup'),
    forgetHostKey: call('rental.forgetHostKey'),
    start: call('rental.start'),
    stop: call('rental.stop'),
    destroy: call('rental.destroy'),
    keepOneHour: call('rental.keepOneHour'),
    setLimits: call('rental.setLimits'),
    log: call('rental.log'),
    machines: call('rental.machines'),
    ignoreMachine: call('rental.ignoreMachine'),
    unignoreMachine: call('rental.unignoreMachine'),
    favoriteMachine: call('rental.favoriteMachine'),
    unfavoriteMachine: call('rental.unfavoriteMachine')
  },
  notifications: { get: call('notifications.get'), set: call('notifications.set'), test: call('notifications.test') },
  datasets: {
    preview: call('datasets.preview'),
    chooseFolder: call('datasets.chooseFolder'),
    run: call('datasets.run'),
    openFolder: call('datasets.openFolder')
  },
  on: {
    jobs: (cb) => subscribe('jobs', cb),
    preview: (cb) => subscribe('preview', cb),
    servers: (cb) => subscribe('servers', cb),
    libraryAdded: (cb) => subscribe('libraryAdded', cb),
    tests: (cb) => subscribe('tests', cb),
    likeness: (cb) => subscribe('likeness', cb),
    clipUpscales: (cb) => subscribe('clipUpscales', cb),
    phoneStatus: (cb) => subscribe('phoneStatus', cb),
    sendTo: (cb) => subscribe('sendTo', () => cb()),
    rental: (cb) => subscribe('rental', cb),
    openPage: (cb) => subscribe('openPage', cb)
  }
}

contextBridge.exposeInMainWorld('studio', api)
