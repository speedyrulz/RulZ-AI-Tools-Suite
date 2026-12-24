import type { LoraEntry } from '@shared/loraFiles'
import type { LibraryItem } from '@shared/types'
import { createElement, type ReactElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { LoraPicker } from '@renderer/components/LoraPicker'
import { RESCAN_LABEL } from '@renderer/components/RescanButton'
import { TooltipProvider } from '@renderer/components/ui'
import { sampleSettings } from '@renderer/dev/fakeStudio'
import { LORA_LIST_CAP, NO_DATES_NOTE, moreText, orderLoras } from '@renderer/lib/loras'
import { CreatePage } from '@renderer/pages/CreatePage'
import { EditPage } from '@renderer/pages/EditPage'
import { VideoPage } from '@renderer/pages/VideoPage'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { resetEditModule, useEdit } from '@renderer/stores/edit'
import { useServers } from '@renderer/stores/servers'
import { boot, teardown, type Harness } from './helpers'

// renderToString reads a store's initial state: serve the current one (same trick as smoke.test.tsx).
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => z.useStore(live as never, selector as never)
      return Object.assign(hook, api)
    }
  }
})

const html = (el: ReactElement): string => renderToString(createElement(TooltipProvider, null, el)).replaceAll('<!-- -->', '')

const lora = (file: string, addedAt?: number): LoraEntry => ({
  file, familySource: 'unknown', adapter: 'lora', triggers: [], triggerSource: 'none', ...(addedAt === undefined ? {} : { addedAt })
})

let h: Harness
beforeEach(async () => {
  h = await boot()
  useEdit.setState(useEdit.getInitialState(), true)
  resetEditModule()
})
afterEach(() => {
  resetEditModule()
  teardown()
})

describe('the order of the LoRA list', () => {
  const list = [lora('b', 10), lora('z'), lora('a', 5), lora('c', 20), lora('m')]
  it('puts the newest first and the ones without a date after them by name', () => {
    expect(orderLoras(list, 'newest').map((l) => l.file)).toEqual(['c', 'b', 'a', 'm', 'z'])
  })
  it('sorts by name, also when there are no dates at all', () => {
    expect(orderLoras(list, 'name').map((l) => l.file)).toEqual(['a', 'b', 'c', 'm', 'z'])
    expect(orderLoras([lora('b'), lora('a')], 'newest').map((l) => l.file)).toEqual(['a', 'b'])
  })
  it('says how many are cut off', () => {
    expect(moreText(LORA_LIST_CAP)).toBeNull()
    expect(moreText(LORA_LIST_CAP + 40)).toBe('40 more, type to narrow')
  })
})

describe('the LoRA picker', () => {
  const picker = (loras: LoraEntry[], extra: Partial<Parameters<typeof LoraPicker>[0]> = {}): string =>
    html(createElement(LoraPicker, { loras, taken: [], onPick: () => undefined, onClose: () => undefined, ...extra }))

  it('lists newest first, leaves out what is taken, and cuts at the cap with the real number', () => {
    const many = Array.from({ length: LORA_LIST_CAP + 3 }, (_, i) => lora(`l${String(i).padStart(3, '0')}.safetensors`, i + 1))
    const out = picker(many, { taken: ['l000.safetensors'] })
    expect(out).toContain('2 more, type to narrow')
    expect(out.indexOf('l082.safetensors')).toBeLessThan(out.indexOf('l081.safetensors'))
    expect(out).not.toContain('l000.safetensors')
    expect(out).not.toContain('there are no dates')
  })

  it('says why there are no dates, and follows the order chosen for the window', () => {
    expect(picker([lora('x')]).replaceAll('&#x27;', "'")).toContain(NO_DATES_NOTE)
    useCatalog.getState().setLoraOrder('name')
    const out = picker([lora('b.safetensors', 9), lora('a.safetensors', 1)])
    expect(out.indexOf('a.safetensors')).toBeLessThan(out.indexOf('b.safetensors'))
  })

  it('shows the family, or only the file where the list is of one family', () => {
    expect(picker([lora('dir/x.safetensors')])).toContain('family unknown')
    const out = picker([lora('dir/x.safetensors')], { showFamily: false })
    expect(out).toContain('dir/x.safetensors')
    expect(out).not.toContain('family unknown')
    expect(picker([], { emptyText: 'Nothing here.' })).toContain('Nothing here.')
  })
})

describe('rescan', () => {
  it('is offered on the LoRA and Advanced cards of Video', async () => {
    teardown()
    h = await boot({ withVideo: true })
    expect(html(createElement(VideoPage)).split(`aria-label="${RESCAN_LABEL}"`)).toHaveLength(3)
  })

  it('is offered on the LoRA and Model cards of Create and Edit', () => {
    useEdit.getState().ensureRecipe()
    for (const page of [CreatePage, EditPage]) {
      expect(html(createElement(page)).split(`aria-label="${RESCAN_LABEL}"`)).toHaveLength(3)
    }
  })

  it('reads the lists again, one at a time, and keeps the picks', async () => {
    const api = h.fake
    const state = h.fake.fake.state
    useCreate.getState().addLora(useCatalog.getState().loras[0])
    const picked = useCreate.getState().loras
    let release: () => void = () => undefined
    const rescan = vi.spyOn(api.models, 'rescan').mockImplementation(() => new Promise<void>((res) => (release = res)))
    state.loras = [lora('fresh.safetensors', 1)]
    const first = useCatalog.getState().rescan()
    expect(useCatalog.getState().rescanning).toBe(true)
    expect(await useCatalog.getState().rescan()).toBe(false)
    expect(rescan).toHaveBeenCalledTimes(1)
    release()
    expect(await first).toBe(true)
    expect(useCatalog.getState().rescanning).toBe(false)
    expect(useCatalog.getState().loras.map((l) => l.file)).toEqual(['fresh.safetensors'])
    expect(useCreate.getState().loras).toEqual(picked)
  })

  it('empties a folder whose last file is gone, but not while no server answers', async () => {
    await useCatalog.getState().ensureFolder('upscale_models')
    useCatalog.setState((s) => ({ files: { ...s.files, upscale_models: ['gone.pth'] } }))
    vi.spyOn(h.fake.models, 'list').mockResolvedValue([])
    await useCatalog.getState().reloadForServers()
    expect(useCatalog.getState().files.upscale_models).toEqual(['gone.pth'])
    await useCatalog.getState().rescan()
    expect(useCatalog.getState().files.upscale_models).toEqual([])
    useCatalog.setState((s) => ({ files: { ...s.files, upscale_models: ['kept.pth'] } }))
    useServers.setState((s) => ({ statuses: s.statuses.map((x) => ({ ...x, online: false })) }))
    await useCatalog.getState().rescan()
    expect(useCatalog.getState().files.upscale_models).toEqual(['kept.pth'])
  })

  it('drops an answer that was asked for before it', async () => {
    let release: (l: LoraEntry[]) => void = () => undefined
    vi.spyOn(h.fake.models, 'loras').mockImplementationOnce(() => new Promise((res) => (release = res)))
    const stale = useCatalog.getState().refreshLoras()
    h.fake.fake.state.loras = [lora('fresh.safetensors')]
    await useCatalog.getState().rescan()
    release([lora('stale.safetensors')])
    await stale
    expect(useCatalog.getState().loras.map((l) => l.file)).toEqual(['fresh.safetensors'])
  })

  it('keeps the date of a LoRA whose trigger words are edited', async () => {
    const [first] = useCatalog.getState().loras
    useCatalog.setState({ loras: [{ ...first, addedAt: 123 }] })
    await useCatalog.getState().setTriggers(first.file, ['word'])
    expect(useCatalog.getState().loras[0]).toMatchObject({ addedAt: 123, triggers: ['word'] })
  })
})

describe('the card Edit starts on when a gallery picture is opened', () => {
  function item(serverId: string): LibraryItem {
    const base = structuredClone(h.fake.fake.state.items[0])
    const recipe = useCatalog.getState().recipes.find((r) => r.id === 'krea2-turbo-t2i')!
    const made: LibraryItem = { ...base, id: `from-${serverId}`, settings: sampleSettings(recipe, 1, 'x'), server: { ...base.server, id: serverId } }
    h.fake.fake.state.items.push(made)
    return made
  }
  const open = async (serverId: string): Promise<string> => {
    await useEdit.getState().openWithItem(item(serverId), 'image-to-image')
    return useEdit.getState().gpu
  }
  const own = (): string[] => useServers.getState().servers.map((s) => s.id)

  it('is the card that made it', async () => {
    const [a, b] = own()
    useEdit.getState().setGpu(a)
    expect(await open(b)).toBe(b)
  })

  it('is the default card when that server is gone, disabled or a rental', async () => {
    const [a] = own()
    useApp.setState({ settings: { ...useApp.getState().settings!, defaultGpu: 'both' } })
    useEdit.getState().setGpu(a)
    expect(await open('gone')).toBe('both')
    useServers.setState({ servers: useServers.getState().servers.map((s) => (s.id === a ? { ...s, enabled: false } : s)) })
    expect(await open(a)).toBe('both')
    const template = useServers.getState().servers[0]
    useServers.setState({
      servers: [...useServers.getState().servers, { ...template, id: 'rental:1', source: 'rental', enabled: true }],
      statuses: [...useServers.getState().statuses, { ...useServers.getState().statuses[0], id: 'rental:1', online: true }]
    })
    expect(await open('rental:1')).toBe('both')
  })
})
