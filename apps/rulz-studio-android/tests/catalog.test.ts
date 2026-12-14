import { afterEach, describe, expect, it, vi } from 'vitest'
import { link } from '../src/lib/remote'
import { failureText, useCatalog } from '../src/stores/catalog'

describe('catalog load', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    useCatalog.getState().clear()
  })

  it('keeps what loaded and names only the part that failed', async () => {
    vi.spyOn(link, 'invoke').mockImplementation((async (channel: string) => {
      switch (channel) {
        case 'recipes.list':
          return [{ id: 'r1' }]
        case 'models.loras':
          throw new Error('Too slow.')
        case 'phone.servers':
          return [{ id: 's1' }]
        case 'servers.status':
          return []
        case 'phone.settings':
          return { defaultGpu: 'all' }
        default:
          return []
      }
    }) as never)
    await useCatalog.getState().load()
    const s = useCatalog.getState()
    expect(s.recipes).toEqual([{ id: 'r1' }])
    expect(s.servers).toEqual([{ id: 's1' }])
    expect(s.defaultGpu).toBe('all')
    expect(s.loaded).toBe(true)
    expect(s.error).toBe("Couldn't read the LoRAs: Too slow.")
  })

  it('is not loaded, with an error, when the recipes fail; a later good load clears it', async () => {
    const spy = vi.spyOn(link, 'invoke').mockRejectedValue(new Error('Not connected to pc.'))
    await useCatalog.getState().load()
    expect(useCatalog.getState().loaded).toBe(false)
    expect(useCatalog.getState().error).toContain('Not connected to pc.')
    spy.mockImplementation((async (channel: string) => (channel === 'phone.settings' ? { defaultGpu: 'both' } : [])) as never)
    await useCatalog.getState().load()
    expect(useCatalog.getState().loaded).toBe(true)
    expect(useCatalog.getState().error).toBe('')
  })

  it('lists several failed parts in words', () => {
    expect(failureText([{ part: 'the LoRAs', reason: new Error('x') }, { part: 'the cards', reason: 'y' }, { part: 'the settings', reason: 'z' }])).toBe("Couldn't read the LoRAs, the cards and the settings: x")
  })
})
