import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { RecipeSummary } from '../src/shared/types'
import { useCatalog } from '../src/stores/catalog'
import { useCreate } from '../src/stores/create'
import { useLink } from '../src/stores/link'
import { useVideo } from '../src/stores/video'
import { link } from '../src/lib/remote'

const store = new Map<string, string>()
beforeEach(() => {
  store.clear()
  vi.restoreAllMocks()
  vi.spyOn(link, 'invoke').mockResolvedValue([] as never)
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => void store.set(k, v),
    removeItem: (k: string) => void store.delete(k)
  })
  useCreate.getState().reset()
  useVideo.getState().reset()
})

const p = (key: string, kind: string, def: string | number) => ({ key, label: key, kind, targets: [], default: def })
const variant = { id: 'v', label: 'V', models: {}, defaults: {}, ramGiB: 1, vramMiB: 1 }
const image = { id: 'img', version: 1, family: 'f', label: 'Img', task: 'text-to-image', params: [p('prompt', 'text', ''), p('seed', 'seed', 0), p('width', 'int', 512), p('height', 'int', 512)], modelSlots: [], variants: [variant], sizes: [[512, 512]] } as unknown as RecipeSummary
const video = { id: 'vid', version: 1, family: 'f', label: 'Vid', task: 'text-to-video', params: [p('prompt', 'text', ''), p('seed', 'seed', 0), p('width', 'int', 768), p('height', 'int', 512), p('length', 'int', 125), p('knots', 'text', '1')], modelSlots: [], variants: [variant], sizes: [[768, 512]] } as unknown as RecipeSummary
const computer = (id: string) => ({ id, name: id, host: `100.0.0.${id.length}`, port: 7422, token: 't' })

function setUp(): void {
  useCatalog.setState({ recipes: [image, video], loaded: true })
  useLink.setState({ computers: [computer('A'), computer('BB')], currentId: 'A' })
}

describe('form init when the computer changes meanwhile', () => {
  it('Create: takes the saved form of the current computer', async () => {
    setUp()
    store.set('lastCreate.A', JSON.stringify({ recipeId: 'img', variantId: 'v', values: { prompt: 'of A' }, seed: 5, seedMode: 'fixed', count: 1 }))
    await useCreate.getState().init()
    expect(useCreate.getState().form?.values.prompt).toBe('of A')
  })

  it('Create: discards what it read when another computer became current during the read', async () => {
    setUp()
    store.set('lastCreate.A', JSON.stringify({ recipeId: 'img', variantId: 'v', values: { prompt: 'of A' } }))
    const init = useCreate.getState().init()
    useLink.setState({ currentId: 'BB' })
    useCreate.getState().reset()
    await init
    expect(useCreate.getState().form).toBeNull()
    expect(useCreate.getState().ready).toBe(false)
  })

  it('Video: discards what it read when another computer became current during the read', async () => {
    setUp()
    store.set('lastVideo.A', JSON.stringify({ mode: 'text', prompt: 'of A' }))
    const init = useVideo.getState().init()
    useLink.setState({ currentId: 'BB' })
    useVideo.getState().reset()
    await init
    expect(useVideo.getState().form).toBeNull()
    expect(useVideo.getState().ready).toBe(false)
  })
})
