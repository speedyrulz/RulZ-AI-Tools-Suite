// Store tests of the likeness scores with a mocked window.rulz. Like scores-ui-store.test.ts this file needs DOM types, so it
// is typechecked by tsconfig.web.json and left out of tsconfig.node.json.
import { describe, expect, it, vi } from 'vitest'
import type { LikenessView } from '../src/shared/likeness'

vi.setConfig({ testTimeout: 30000 })

const view = (otherPhotos: string[] | null): LikenessView => ({ cells: [], groups: [], outdated: 0, meta: null, otherPhotos, blocked: null })

describe('likeness store', () => {
  it('choosing photos reads the shown scores again: they may be made with other photos now', async () => {
    const invoke = vi.fn()
    ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke, on: () => () => undefined } }
    const { useLikeness } = await import('../src/renderer/src/stores/likeness')
    const photos = [{ path: '/bob.jpg', name: 'bob.jpg', missing: false }]
    invoke.mockImplementation(async (ch: string, id?: string) => (ch === 'likeness:pickPhotos' ? photos : ch === 'likeness:view' ? view([`used for ${id}`]) : null))
    useLikeness.setState({ status: { scorer: { state: 'unavailable', reason: 'x' }, photos: [] }, views: { g1: view(null), g2: view(null) } })
    await useLikeness.getState().pickPhotos()
    expect(useLikeness.getState().status?.photos).toEqual(photos)
    expect(useLikeness.getState().views.g1.otherPhotos).toEqual(['used for g1'])
    expect(useLikeness.getState().views.g2.otherPhotos).toEqual(['used for g2'])
  })
})
