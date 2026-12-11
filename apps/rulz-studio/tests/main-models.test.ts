import { describe, expect, it, vi } from 'vitest'
import type { Recipe } from '../src/shared/types'
import type { ComfyClient, RecipeService, ServerHandle } from '../src/main/contracts'
import { createModelService } from '../src/main/models'

function handle(id: string, files: string[]): { h: ServerHandle; list: ReturnType<typeof vi.fn> } {
  const list = vi.fn(async () => files)
  const client = { listModels: list, objectInfo: async () => ({}) } as unknown as ComfyClient
  return { h: { config: { id, name: id, url: `http://${id}`, source: 'manual', enabled: true }, client }, list }
}
const recipe = { id: 'r', version: 3, modelSlots: [{ slot: 'diffusion', folder: 'diffusion_models' }] } as unknown as Recipe

describe('model service', () => {
  it('lists from the first online server and caches for 30 s', async () => {
    const a = handle('a', ['x']); const b = handle('b', ['y'])
    let t = 0
    const svc = createModelService({
      handles: () => [a.h, b.h], recipes: {} as RecipeService, loras: {} as never, isOnline: (id) => id === 'b', now: () => t
    })
    expect(await svc.list('vae')).toEqual(['y'])
    await svc.list('vae')
    expect(b.list).toHaveBeenCalledTimes(1)
    t = 31_000
    await svc.list('vae')
    expect(b.list).toHaveBeenCalledTimes(2)
    await expect(svc.list('vae', 'a')).rejects.toThrow(/not online/)
  })

  it('checks per online server and reports a build failure as a bad value', async () => {
    const a = handle('a', ['m']); const b = handle('b', [])
    const check = vi.fn((_g, _o, lists: Record<string, string[]>, id: string) => ({
      serverId: id, ok: lists.diffusion_models.includes('m'), missingNodes: [], missingModels: [], badValues: []
    }))
    const recipes = { get: () => recipe, build: vi.fn(() => ({ graph: {} })), check } as unknown as RecipeService
    const svc = createModelService({ handles: () => [a.h, b.h], recipes, loras: {} as never, isOnline: () => true })
    const r = await svc.check('r', 'turbo', { diffusion: 'm' })
    expect(r.map((c) => [c.serverId, c.ok])).toEqual([['a', true], ['b', false]])
    expect((recipes.build as ReturnType<typeof vi.fn>).mock.calls[0][0]).toMatchObject({ recipeVersion: 3, loras: [] })
    ;(recipes.build as ReturnType<typeof vi.fn>).mockImplementation(() => { throw new Error('No model file chosen') })
    const bad = await svc.check('r', 'turbo', {})
    expect(bad[0].ok).toBe(false)
    expect(bad[0].badValues[0].reason).toMatch(/No model file/)
    const off = createModelService({ handles: () => [a.h], recipes, loras: {} as never, isOnline: () => false })
    expect(await off.check('r', 'turbo', {})).toEqual([])
  })

  it('does not serve a server\'s lists after its address changed', async () => {
    const a = handle('a', ['old'])
    const cfg = a.h.config
    const svc = createModelService({ handles: () => [a.h], recipes: {} as RecipeService, loras: {} as never, isOnline: () => true, now: () => 0 })
    expect(await svc.list('vae')).toEqual(['old'])
    const moved = handle('a', ['new'])
    moved.h.config = { ...cfg, url: 'http://127.0.0.1:9999' }
    const svc2Handles = [a.h]
    const svc3 = createModelService({ handles: () => svc2Handles, recipes: {} as RecipeService, loras: {} as never, isOnline: () => true, now: () => 0 })
    expect(await svc3.list('vae')).toEqual(['old'])
    svc2Handles[0] = moved.h
    expect(await svc3.list('vae')).toEqual(['new'])
  })
})
