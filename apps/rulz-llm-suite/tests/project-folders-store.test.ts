/// <reference lib="dom" />
// Project folders in the chat store, with a fake IPC that keeps chats, folders and settings like main does: new, moved and
// handed-off chats, following the model, rename and delete with failures on the way.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SAMPLING } from '@shared/defaults'
import type { ChatRequest, Conversation, ConversationSummary, FolderProject, LoadedInstance, ModelEntry, Preset, StreamEvent } from '@shared/types'
import { gateFake, type GateFake } from './helpers/gateFake'

const toast = Object.assign(vi.fn(), { error: vi.fn(), message: vi.fn(), success: vi.fn(), warning: vi.fn() })
vi.mock('sonner', () => ({ toast }))

const listeners = new Map<string, ((p: unknown) => void)[]>()
const emit = (channel: string, p: unknown): void => (listeners.get(channel) ?? []).forEach((fn) => fn(p))
let lock: GateFake
let disk: { chats: Map<string, Conversation>; folders: string[]; settings: Map<string, FolderProject> }
let calls: { channel: string; args: unknown[] }[] = []
/** Throws for the calls a test wants to fail. */
let fail: (channel: string, args: unknown[]) => boolean = () => false
/** Runs before a call is answered. */
let during: (channel: string, args: unknown[]) => void = () => undefined

const summary = (c: Conversation): ConversationSummary => ({ id: c.id, title: c.title, folder: c.folder, pinned: c.pinned, updatedAt: c.updatedAt, messageCount: c.messages.length, modelId: c.modelId, ...(c.re ? { reOutcome: c.re.outcome } : {}) })
const preset: Preset = { id: 'p1', name: 'Preset', systemPrompt: 'Preset prompt.', sampling: { ...DEFAULT_SAMPLING, topK: 9 }, updatedAt: 1 }

vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', {
  matchMedia: () => ({ matches: false, addEventListener: () => undefined }),
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      during(channel, args)
      if (fail(channel, args)) throw new Error(`${channel} failed`)
      const g = lock.handle(channel, args)
      if (g) return g.value
      switch (channel) {
        case 'conversations:list':
          return [...disk.chats.values()].map(summary)
        case 'conversations:get':
          return structuredClone(disk.chats.get(args[0] as string) ?? null)
        case 'conversations:save': {
          const c = JSON.parse(JSON.stringify(args[0])) as Conversation
          disk.chats.set(c.id, c)
          return summary(c)
        }
        case 'folders:list':
          return [...disk.folders]
        case 'folders:save':
          disk.folders = [...(args[0] as string[])]
          return undefined
        case 'folders:settings':
          return [...disk.settings]
        case 'folders:saveSettings':
          if (args[1]) disk.settings.set(args[0] as string, args[1] as FolderProject)
          else disk.settings.delete(args[0] as string)
          return undefined
        case 'presets:list':
          return [preset]
        case 'presets:delete':
        case 're:poolChats':
          return []
        case 'models:modeDefaults':
          return {}
        default:
          return null
      }
    },
    on: (channel: string, fn: (p: unknown) => void) => {
      listeners.set(channel, [...(listeners.get(channel) ?? []), fn])
      return () => undefined
    }
  }
})

const own = (systemPrompt: string, temperature: number) => ({ chat: { load: null, sampling: { ...DEFAULT_SAMPLING, temperature }, systemPrompt } })
const chat = (id: string, over: Partial<Conversation> = {}): Conversation =>
  ({ id, title: id, folder: null, pinned: false, createdAt: 1, updatedAt: 1, modelId: 'A', systemPrompt: 'Be A.', sampling: { ...DEFAULT_SAMPLING, temperature: 0.1 }, adapters: null, presetId: null, messages: [], ...over }) as Conversation
const said = { messages: [{ id: 'u', role: 'user' as const, content: 'hello', createdAt: 1 }], systemPrompt: 'my own prompt' }
const instance = (id: string): LoadedInstance => ({ instanceId: `i-${id}`, modelId: id, modelName: id, status: 'ready', adapters: [], config: {} }) as unknown as LoadedInstance
const waitFor = (test: () => boolean): Promise<void> => vi.waitFor(() => expect(test()).toBe(true), { timeout: 5000, interval: 5 })

let useChat: typeof import('../src/renderer/src/stores/chat').useChat
let useModels: typeof import('../src/renderer/src/stores/models').useModels
const store = () => useChat.getState()
const cur = (): Conversation => store().current!
const use = (id: string | null, ...loaded: string[]): void => useModels.setState({ activeModelId: id, instances: loaded.map(instance) })
/** The text of the newest toast with an action, and the action. */
const offered = (fn: { mock: { calls: unknown[][] } } = toast): { text: string; click: () => void } | null => {
  const call = fn.mock.calls.at(-1) as [string, { action?: { onClick: () => void } }?] | undefined
  return call?.[1]?.action ? { text: call[0], click: call[1].action.onClick } : null
}

const start = async (over: Partial<typeof disk> = {}): Promise<void> => {
  vi.resetModules()
  listeners.clear()
  calls = []
  fail = () => false
  during = () => undefined
  for (const fn of [toast, toast.error, toast.success, toast.warning]) fn.mockClear()
  lock = gateFake(1, (s) => emit('gate:changed', s))
  disk = { chats: new Map(), folders: ['Work'], settings: new Map([['Work', { instructions: 'Do it.' }]]), ...over }
  ;({ useChat } = await import('../src/renderer/src/stores/chat'))
  ;({ useModels } = await import('../src/renderer/src/stores/models'))
  await store().init()
  useModels.setState({
    models: ['A', 'B', 'X'].map((id) => ({ id, name: id, files: [], info: null })) as unknown as ModelEntry[],
    scanned: true,
    modeDefaults: { A: own('Be A.', 0.1), B: own('Be B.', 0.2), X: own('Be X.', 0.3) }
  })
  use('A', 'A')
}
const filed = (...chats: Conversation[]): Partial<typeof disk> => ({ chats: new Map(chats.map((c) => [c.id, c])) })

beforeEach(() => start())

describe('a new chat', () => {
  it('in a folder starts with its settings, and a loose one without', async () => {
    disk.settings.clear()
    await store().saveFolderProject('Work', { instructions: 'Do it.', presetId: 'p1', ragFolders: ['r1'] })
    const c = await store().newChat('Work')
    expect(c).toMatchObject({ folder: 'Work', systemPrompt: 'Preset prompt.\n\nDo it.', presetId: 'p1', ragFolders: ['r1'], sampling: { topK: 9 }, modelId: 'A' })
    expect(disk.chats.get(c.id)).toMatchObject({ folder: 'Work', ragFolders: ['r1'] })
    const loose = await store().newChat()
    expect(loose.id).not.toBe(c.id)
    expect(loose).toMatchObject({ folder: null, systemPrompt: 'Be A.', presetId: null })
    expect(loose.ragFolders).toBeUndefined()
  })

  it('reuses the empty chat of the same folder, but not one with settings of its own', async () => {
    const first = await store().newChat('Work')
    expect((await store().newChat('Work')).id).toBe(first.id)
    store().mutateCurrent((c) => ({ ...c, systemPrompt: 'mine' }))
    const second = await store().newChat('Work')
    expect(second.id).not.toBe(first.id)
    expect(second.systemPrompt).toBe('Be A.\n\nDo it.')
    await waitFor(() => disk.chats.get(first.id)?.systemPrompt === 'mine')
  })

  it('follows two model switches with the instructions once on top', async () => {
    await store().newChat('Work')
    for (const [id, prompt, temperature] of [['B', 'Be B.', 0.2], ['X', 'Be X.', 0.3], ['A', 'Be A.', 0.1]] as const) {
      use(id, id)
      expect(cur()).toMatchObject({ systemPrompt: `${prompt}\n\nDo it.`, modelId: id, sampling: { temperature } })
    }
    // Also once it was left and opened again.
    const id = cur().id
    await store().newChat()
    use('B', 'B')
    await store().open(id)
    expect(cur().systemPrompt).toBe('Be A.\n\nDo it.')
    use('X', 'X')
    expect(cur().systemPrompt).toBe('Be X.\n\nDo it.')
    use('B', 'B')
    expect(cur().systemPrompt).toBe('Be B.\n\nDo it.')
  })

  it('falls back to the model for a missing preset or model', async () => {
    await store().saveFolderProject('Work', { instructions: 'Do it.', presetId: 'gone', modelId: 'gone' })
    expect(await store().newChat('Work')).toMatchObject({ systemPrompt: 'Be A.\n\nDo it.', presetId: null, modelId: 'A' })
    expect(toast.error).not.toHaveBeenCalled()
  })

  it('starts with the preferred model only when nothing is loaded, and never switches to it', async () => {
    await store().saveFolderProject('Work', { modelId: 'X' })
    expect(await store().newChat('Work')).toMatchObject({ modelId: 'A', systemPrompt: 'Be A.' })
    expect(useModels.getState().activeModelId).toBe('A')
    await store().newChat()
    // Loaded as well: the composer offers it, for a new chat and for the empty one that is there.
    use('A', 'A', 'X')
    for (let i = 0; i < 2; i++) {
      expect(await store().newChat('Work')).toMatchObject({ modelId: 'A', systemPrompt: 'Be A.' })
      expect(useModels.getState().activeModelId).toBe('A')
    }
    // Taking the offer: the open chat follows.
    useModels.getState().setActive('X')
    expect(cur()).toMatchObject({ folder: 'Work', modelId: 'X', systemPrompt: 'Be X.' })
    use(null)
    await store().newChat()
    expect(await store().newChat('Work')).toMatchObject({ modelId: 'X', systemPrompt: 'Be X.' })
    expect(useModels.getState().activeModelId).toBeNull()
    expect(calls.some((c) => /^instances:(load|ensure|unload)/.test(c.channel))).toBe(false)
  })

  it('made before the scan ended opens the picker when its preferred model turns out to be missing', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const openPicker = vi.fn()
    useApp.setState({ openPicker })
    await store().saveFolderProject('Work', { modelId: 'gone' })
    use(null)
    useModels.setState({ scanned: false })
    await store().newChat('Work')
    useModels.setState({ scanned: true })
    await store().send('hello', [])
    expect(openPicker).toHaveBeenCalledTimes(1)
    expect(toast.error).not.toHaveBeenCalled()
    expect(calls.some((c) => c.channel === 'instances:ensure')).toBe(false)
    expect(cur().messages.map((m) => m.content)).toEqual(['hello'])
    // One that is there is loaded as before.
    await store().saveFolderProject('Work', { modelId: 'X' })
    await store().newChat('Work')
    void store().send('hello', [])
    await waitFor(() => calls.some((c) => c.channel === 'instances:ensure' && c.args[0] === 'X'))
  })

  it('never goes to OpenRouter by itself, also when nothing is loaded', async () => {
    const { useApp } = await import('../src/renderer/src/stores/app')
    const { modelOffer } = await import('../src/renderer/src/lib/modes')
    const openPicker = vi.fn()
    useApp.setState({ openPicker })
    const id = 'openrouter/some/model'
    const paid = { id, name: 'Paid', files: [], info: null, cloud: {} } as unknown as ModelEntry
    useModels.setState((s) => ({ models: [...s.models, paid] }))
    await store().saveFolderProject('Work', { modelId: id })
    use(null)
    expect((await store().newChat('Work')).modelId).toBeNull()
    expect(modelOffer(cur(), store().folderProjects.get('Work'), useModels.getState().models, [], null)).toEqual({ model: paid, action: 'connect' })
    await store().send('hello', [])
    expect(openPicker).toHaveBeenCalledTimes(1)
    expect(calls.some((c) => c.channel === 'instances:ensure')).toBe(false)
  })

  it('does not change the model under a reply in another chat', async () => {
    await store().saveFolderProject('Work', { modelId: 'X' })
    use('A', 'A', 'X')
    useChat.setState({ generation: { requestId: 'r', conversationId: 'other', messageId: 'm', promptProgress: null } })
    expect((await store().newChat('Work')).modelId).toBe('A')
    expect(useModels.getState().activeModelId).toBe('A')
  })
})

describe('moving a chat', () => {
  it('gives an untouched empty chat the settings of its new place, both ways', async () => {
    await store().saveFolderProject('Work', { instructions: 'Do it.', ragFolders: ['r1'] })
    const { id } = await store().newChat()
    await store().moveToFolder(id, 'Work')
    expect(cur()).toMatchObject({ folder: 'Work', systemPrompt: 'Be A.\n\nDo it.', ragFolders: ['r1'] })
    use('B', 'B')
    expect(cur().systemPrompt).toBe('Be B.\n\nDo it.')
    await store().moveToFolder(id, null)
    expect(cur()).toMatchObject({ folder: null, systemPrompt: 'Be B.' })
    expect(disk.chats.get(id)?.ragFolders).toBeUndefined()
  })

  it('that is empty and off screen still follows the model after a switch', async () => {
    await start(filed(chat('used', said)))
    const { id } = await store().newChat()
    await store().open('used')
    use('B', 'B')
    await store().moveToFolder(id, 'Work')
    await store().open(id)
    expect(cur().systemPrompt).toBe('Be B.\n\nDo it.')
    use('X', 'X')
    expect(cur()).toMatchObject({ systemPrompt: 'Be X.\n\nDo it.', modelId: 'X' })
    await store().moveToFolder(id, null)
    expect(cur().systemPrompt).toBe('Be X.')
  })

  it('never rewrites a used chat; applying changes its settings and no message, and can be undone', async () => {
    const mine = chat('c', { ...said, ragFolders: ['mine'], title: 'T' })
    await start({ ...filed(mine, chat('open')), settings: new Map([['Work', { instructions: 'Do it.', ragFolders: ['r1'] }]]) })
    await store().open('open')
    await store().moveToFolder('c', 'Work')
    expect(disk.chats.get('c')).toEqual({ ...mine, folder: 'Work' })
    expect(offered()?.text).toContain('Moved to "Work"')
    offered()!.click()
    await waitFor(() => toast.success.mock.calls.length === 1)
    expect(disk.chats.get('c')).toEqual({ ...mine, folder: 'Work', systemPrompt: 'Be A.\n\nDo it.', sampling: { ...DEFAULT_SAMPLING, temperature: 0.1 }, ragFolders: ['r1'] })
    offered(toast.success)!.click()
    await waitFor(() => disk.chats.get('c')?.systemPrompt === 'my own prompt')
    expect(disk.chats.get('c')).toEqual({ ...mine, folder: 'Work' })
  })

  it('leaves the chat of a batch run, a chat that is replying and an RE session alone', async () => {
    const re = { target: 'x', goal: 'g', collect: false, outcome: 'unrated' } as Conversation['re']
    await start(filed(chat('pool', { folder: 'Work' }), chat('busy', { folder: 'Work', ...said }), chat('re', { re })))
    const before = structuredClone([...disk.chats])
    useChat.setState({ poolChats: ['pool'], generation: { requestId: 'r', conversationId: 'busy', messageId: 'm', promptProgress: null } })
    await store().applyProjectSettings('pool')
    await store().applyProjectSettings('busy')
    await store().moveToFolder('pool', null)
    expect([...disk.chats]).toEqual(before)
    await store().moveToFolder('re', 'Work')
    await store().applyProjectSettings('re')
    expect(disk.chats.get('re')).toEqual({ ...chat('re', { re }), folder: 'Work' })
    expect(offered()).toBeNull()
  })
})

describe('project settings', () => {
  it('saving updates only the open, untouched empty chat', async () => {
    const used = chat('used', { folder: 'Work', ...said })
    await start(filed(used, chat('other', { folder: 'Work', systemPrompt: 'Be A.\n\nDo it.' })))
    const { id } = await store().newChat('Work')
    const { updatedAt } = cur()
    await store().saveFolderProject('Work', { instructions: 'Now this.' })
    expect(cur()).toMatchObject({ id, systemPrompt: 'Be A.\n\nNow this.', updatedAt })
    use('B', 'B')
    expect(cur().systemPrompt).toBe('Be B.\n\nNow this.')
    expect(disk.chats.get('used')).toEqual(used)
    expect(disk.chats.get('other')?.systemPrompt).toBe('Be A.\n\nDo it.')
    store().mutateCurrent((c) => ({ ...c, systemPrompt: 'mine' }))
    await store().saveFolderProject('Work', null)
    expect(cur().systemPrompt).toBe('mine')
    expect(disk.settings.has('Work')).toBe(false)
  })

  it('that failed to save change nothing', async () => {
    await store().newChat('Work')
    fail = (channel) => channel === 'folders:saveSettings'
    expect(await store().saveFolderProject('Work', { instructions: 'New.' })).toBe(false)
    expect(store().folderProjects.get('Work')).toEqual({ instructions: 'Do it.' })
    expect(cur().systemPrompt).toBe('Be A.\n\nDo it.')
  })

  it('that cannot be read are never saved over', async () => {
    let locked = true
    vi.resetModules()
    fail = (channel) => locked && channel === 'folders:settings'
    ;({ useChat } = await import('../src/renderer/src/stores/chat'))
    calls = []
    await store().init()
    expect(store().folders).toEqual(['Work'])
    expect(await store().saveFolderProject('Work', { instructions: 'New.' })).toBe(false)
    expect(await store().renameFolder('Work', 'Job')).toBe(false)
    expect((await store().newChat('Work')).folder).toBe('Work')
    expect(calls.some((c) => c.channel === 'folders:saveSettings' || c.channel === 'folders:save')).toBe(false)
    locked = false
    expect(await store().loadFolderProjects()).toBe(true)
    expect(store().folderProjects.get('Work')).toEqual({ instructions: 'Do it.' })
  })

  it('a preset saved from a project chat does not double the instructions', async () => {
    useChat.setState({ presets: [{ ...preset, systemPrompt: 'Preset prompt.\n\nDo it.' }] })
    await store().saveFolderProject('Work', { instructions: 'Do it.', presetId: 'p1' })
    expect((await store().newChat('Work')).systemPrompt).toBe('Preset prompt.\n\nDo it.')
  })
})

describe('renaming a folder', () => {
  const two = (): Partial<typeof disk> => filed(chat('a', { folder: 'Work', ...said }), chat('b', { folder: 'Work' }), chat('c'))
  const folderOf = (id: string): string | null | undefined => disk.chats.get(id)?.folder

  it('takes the chats and settings along and changes nothing else in them', async () => {
    await start(two())
    const before = structuredClone(disk.chats)
    expect(await store().renameFolder('Work', ' Job ')).toBe(true)
    expect(disk.folders).toEqual(['Job'])
    expect([...disk.settings]).toEqual([['Job', { instructions: 'Do it.' }]])
    for (const id of ['a', 'b']) expect(disk.chats.get(id)).toEqual({ ...before.get(id), folder: 'Job' })
    expect(disk.chats.get('c')).toEqual(before.get('c'))
    expect(store().folderProjects.get('Job')).toEqual({ instructions: 'Do it.' })
  })

  it('refuses a blank or taken name, a batch run and a reply in progress', async () => {
    await start({ ...two(), folders: ['Home', 'Work'] })
    calls = []
    expect(await store().renameFolder('Work', '  ')).toBe(false)
    expect(await store().renameFolder('Work', 'Home')).toBe(false)
    useChat.setState({ poolChats: ['b'] })
    expect(await store().renameFolder('Work', 'Job')).toBe(false)
    useChat.setState({ poolChats: [], generation: { requestId: 'r', conversationId: 'a', messageId: 'm', promptProgress: null } })
    expect(await store().renameFolder('Work', 'Job')).toBe(false)
    expect(calls.filter((c) => /^(folders|conversations):save/.test(c.channel))).toEqual([])
    expect(disk.folders).toEqual(['Home', 'Work'])
  })

  it('loses nothing when any of its saves fails', async () => {
    await start(two())
    const saves = /^(folders:save|folders:saveSettings|conversations:save)$/
    // Settings, list, chat, chat, list, settings.
    for (let step = 0; step < 6; step++) {
      await start(two())
      let n = 0
      fail = (channel) => saves.test(channel) && n++ === step
      await store().renameFolder('Work', 'Job')
      expect(n).toBeGreaterThan(step)
      expect([...disk.chats.keys()].sort()).toEqual(['a', 'b', 'c'])
      expect(disk.chats.get('a')?.messages).toEqual(said.messages)
      for (const id of ['a', 'b']) {
        expect(disk.folders).toContain(folderOf(id))
        expect(disk.settings.get(folderOf(id)!)).toEqual({ instructions: 'Do it.' })
      }
      expect(store().folders).toEqual(disk.folders)
      expect(folderOf('c')).toBeNull()
    }
  })

  it('leaves a chat that a batch run takes meanwhile, or that cannot be read, in the old folder', async () => {
    for (const how of ['pool', 'locked']) {
      await start(two())
      await store().open('c')
      if (how === 'pool') during = (channel) => channel === 'folders:save' && useChat.setState({ poolChats: ['b'] })
      else fail = (channel, args) => channel === 'conversations:get' && args[0] === 'b'
      expect(await store().renameFolder('Work', 'Job')).toBe(true)
      expect(disk.folders).toEqual(['Job', 'Work'])
      expect([folderOf('a'), folderOf('b')]).toEqual(['Job', 'Work'])
      expect([...disk.settings.keys()].sort()).toEqual(['Job', 'Work'])
      expect(toast.warning).toHaveBeenCalledTimes(1)
    }
  })

  it('takes a chat made in the folder meanwhile along, and keeps an edit made while a chat was read', async () => {
    await start(two())
    await store().open('c')
    let once = false
    during = (channel, args) => {
      if (channel !== 'conversations:save' || once) return
      once = true
      expect((args[0] as Conversation).folder).toBe('Job')
      void store().newChat('Work')
    }
    await store().renameFolder('Work', 'Job')
    expect(disk.folders).toEqual(['Job'])
    expect([...disk.chats.values()].map((c) => c.folder).sort()).toEqual(['Job', 'Job', 'Job', null].sort())

    await start(two())
    await store().open('c')
    during = (channel, args) => {
      if (channel === 'conversations:get' && args[0] === 'a') useChat.setState({ current: chat('a', { folder: 'Work', ...said, title: 'edited' }) })
    }
    await store().renameFolder('Work', 'Job')
    expect(disk.chats.get('a')).toMatchObject({ folder: 'Job', title: 'edited' })
  })
})

describe('odd names, delete and handoff', () => {
  it('folders named like object members work', async () => {
    for (const name of ['__proto__', 'constructor']) {
      await start({ folders: [], settings: new Map() })
      await store().addFolder(name)
      expect((await store().newChat(name)).systemPrompt).toBe('Be A.')
      await store().saveFolderProject(name, { instructions: 'Odd.' })
      expect(cur().systemPrompt).toBe('Be A.\n\nOdd.')
      await store().renameFolder(name, 'toString')
      expect(cur().folder).toBe('toString')
      expect([...disk.settings]).toEqual([['toString', { instructions: 'Odd.' }]])
    }
  })

  it('a folder is not made over one whose list could not be read, and keeps its settings', async () => {
    await start({ folders: [] })
    fail = (channel) => channel === 'folders:save'
    await store().addFolder('Work')
    expect(store().folders).toEqual([])
    expect([...disk.settings]).toEqual([['Work', { instructions: 'Do it.' }]])
    expect(store().folderProjects.get('Work')).toEqual({ instructions: 'Do it.' })
    // The other way round: settings that cannot be cleared are not taken over by a new folder.
    fail = (channel) => channel === 'folders:saveSettings'
    await store().addFolder('Work')
    expect([store().folders, disk.folders]).toEqual([[], []])
    expect(toast.error).toHaveBeenCalled()
  })

  it('settings that could not be read at start do not come back in a new folder of the same name', async () => {
    let locked = true
    vi.resetModules()
    fail = (channel) => locked && channel === 'folders:settings'
    ;({ useChat } = await import('../src/renderer/src/stores/chat'))
    await store().init()
    calls = []
    // Still locked: nothing is made or deleted.
    await store().removeFolder('Work')
    await store().addFolder('New')
    expect(disk.folders).toEqual(['Work'])
    expect(calls.some((c) => /^folders:save/.test(c.channel))).toBe(false)
    locked = false
    await store().removeFolder('Work')
    expect([disk.folders, disk.settings.size]).toEqual([[], 0])
    // Left over from a folder that was deleted elsewhere.
    disk.settings.set('Work', { instructions: 'Old.' })
    useChat.setState({ folderProjects: new Map(), projectsLoaded: false })
    await store().addFolder('Work')
    expect([disk.folders, disk.settings.size]).toEqual([['Work'], 0])
    expect((await store().newChat('Work')).systemPrompt).not.toContain('Old.')
  })

  it('delete gives an untouched empty chat the plain defaults back, so New chat is a normal one', async () => {
    await store().saveFolderProject('Work', { instructions: 'Do it.', presetId: 'p1', ragFolders: ['r1'] })
    const { id } = await store().newChat('Work')
    await store().removeFolder('Work')
    const next = await store().newChat()
    expect(next).toMatchObject({ id, folder: null, systemPrompt: 'Be A.', presetId: null, sampling: { temperature: 0.1 } })
    expect(next.ragFolders).toBeUndefined()
    expect(disk.chats.get(id)).toMatchObject({ folder: null, systemPrompt: 'Be A.' })
    use('B', 'B')
    expect(cur()).toMatchObject({ id, systemPrompt: 'Be B.' })
  })

  it('delete keeps the chats as they are, and a new folder of that name starts clean', async () => {
    // `b` was edited; `c` is empty and untouched, so it only loses the project's settings.
    const [a, b, c] = [chat('a', { folder: 'Work', ...said }), chat('b', { folder: 'Work', systemPrompt: 'Be A.\n\nDo it. Mine.' }), chat('c', { folder: 'Work', systemPrompt: 'Be A.\n\nDo it.' })]
    await start(filed(a, b, c))
    fail = (channel) => channel === 'folders:save'
    await store().removeFolder('Work')
    expect([disk.folders, store().folders, disk.chats.get('a')?.folder]).toEqual([['Work'], ['Work'], 'Work'])
    // The settings outlive the folder when only their delete fails.
    fail = (channel) => channel === 'folders:saveSettings'
    await store().removeFolder('Work')
    expect([...disk.chats.values()]).toEqual([{ ...a, folder: null }, { ...b, folder: null }, { ...c, folder: null, systemPrompt: 'Be A.' }])
    expect(disk.settings.has('Work')).toBe(true)
    fail = () => false
    await store().addFolder('Work')
    expect(disk.settings.has('Work')).toBe(false)
    expect((await store().newChat('Work')).systemPrompt).toBe('Be A.')
  })

  it('a handoff keeps the folder, the settings and the document folders', async () => {
    useChat.setState({ current: chat('src', { folder: 'Work', ...said, ragFolders: ['r1', 'r2'] }) })
    await store().startHandoff()
    const { requestId } = calls.find((c) => c.channel === 'chat:start')!.args[0] as ChatRequest
    emit('chat:event', { type: 'delta', requestId, content: 'Carry on.' } as StreamEvent)
    emit('chat:event', { type: 'done', requestId, stats: { stopReason: 'stop' } } as StreamEvent)
    await waitFor(() => calls.filter((c) => c.channel === 'chat:start').length === 2)
    expect(cur().id).not.toBe('src')
    expect(cur()).toMatchObject({ folder: 'Work', systemPrompt: 'my own prompt', ragFolders: ['r1', 'r2'] })
    expect(calls.filter((c) => c.channel === 'chat:start')[1].args[0]).toMatchObject({ rag: { folderIds: ['r1', 'r2'] } })
  })

  it('an RE session takes no project settings', async () => {
    await store().newChat('Work')
    use('A', 'A')
    await store().startRe({ target: 'C:\\x.exe', goal: 'Find it', collect: false, modelId: 'A' })
    expect(cur().folder).toBeNull()
    expect(cur().systemPrompt).not.toContain('Do it.')
  })
})

describe('loading the preferred model', () => {
  it('asks before it unloads another one', async () => {
    const need = { needsUnload: true, modelName: 'X', unload: [{ instanceId: 'i-A', modelId: 'A', name: 'A' }] }
    const invoke = window.rulz.invoke
    const seen: unknown[][] = []
    ;(window.rulz as { invoke: unknown }).invoke = (channel: string, ...args: unknown[]) => {
      if (channel !== 'instances:ensure') return (invoke as (...a: unknown[]) => unknown)(channel, ...args)
      seen.push(args)
      return Promise.resolve(need)
    }
    try {
      const loading = useModels.getState().ensure('X', 'chat', undefined, { askToUnload: true })
      await waitFor(() => !!useModels.getState().unloadPrompt)
      useModels.getState().answerUnloadPrompt('cancel')
      expect(await loading).toBeNull()
      expect(seen).toEqual([['X', 'chat', undefined, { mode: 'ask' }]])
      expect(useModels.getState().activeModelId).toBe('A')
    } finally {
      ;(window.rulz as { invoke: unknown }).invoke = invoke
    }
  })
})
