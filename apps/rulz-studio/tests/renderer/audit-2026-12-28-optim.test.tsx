// Speed audit of 2026-12-28: the Gallery keeps the pictures that a reload did not change, and the cards that the Create and
// the Edit page share each work on their own page.
import { act, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { MoreSettings } from '@renderer/components/create/MoreSettings'
import { ModelPicker } from '@renderer/components/create/ModelPicker'
import { EditModelPicker, EditMoreSettings } from '@renderer/components/edit/EditPanels'
import { sameData } from '@renderer/lib/sameData'
import { useCreate } from '@renderer/stores/create'
import { resetEditModule, useEdit } from '@renderer/stores/edit'
import { useGallery } from '@renderer/stores/gallery'
import { miniDom, type MiniNode } from './miniDom'
import { boot, teardown, type Harness } from './helpers'

vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', { addEventListener: () => undefined, removeEventListener: () => undefined, clearTimeout, setTimeout })

let h: Harness
beforeEach(async () => {
  h = await boot()
})
afterEach(teardown)

describe('a reload of the Gallery', () => {
  it('keeps the object of every picture that did not change, so its tile is not drawn again', async () => {
    const g = useGallery.getState
    await g().load()
    const before = g().items
    expect(before.length).toBeGreaterThan(3)
    const stored = h.fake.fake.state.items
    stored.find((i) => i.id === before[1].id)!.rating = before[1].rating === 3 ? 4 : 3
    stored.find((i) => i.id === before[2].id)!.tags = ['changed']
    stored.push({ ...structuredClone(stored[0]), id: 'brand-new', createdAt: before[0].createdAt + 1 })
    await g().reload()

    const after = g().items
    expect(after.map((i) => i.id)).toEqual(['brand-new', ...before.map((i) => i.id)])
    expect(g().total).toBe(before.length + 1)
    expect(after.slice(1).map((i, n) => i === before[n])).toEqual(before.map((_i, n) => n !== 1 && n !== 2))
    expect(after[2].rating).not.toBe(before[1].rating)
    expect(after[3].tags).toEqual(['changed'])
  })

  it('tells what changed from what did not', () => {
    const a = { id: 'x', tags: ['a', 'b'], settings: { values: { seed: 1 } }, parent: undefined }
    expect(sameData(a, structuredClone(a))).toBe(true)
    expect(sameData(a, { ...a, tags: ['a'] })).toBe(false)
    expect(sameData(a, { ...a, settings: { values: { seed: 2 } } })).toBe(false)
    expect(sameData(a, { ...a, rating: 1 })).toBe(false)
    expect(sameData([], {})).toBe(false)
    expect(sameData(null, {})).toBe(false)
  })
})

describe('the model and the "More settings" card', () => {
  let box: MiniNode
  let root: Root
  const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
  const control = (label: string): MiniNode => box.querySelectorAll(`[aria-label="${label}"]`)[0]
  const change = (label: string, value: string): Promise<void> => act(async () => control(label).props.onChange({ target: { value } }))

  beforeEach(async () => {
    useEdit.setState(useEdit.getInitialState(), true)
    resetEditModule()
    useEdit.getState().ensureRecipe()
    box = miniDom()
    root = (await import('react-dom/client')).createRoot(box as unknown as Element)
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    resetEditModule()
  })

  const pages = [
    { name: 'Create', cards: [ModelPicker, MoreSettings], own: useCreate, other: useEdit },
    { name: 'Edit', cards: [EditModelPicker, EditMoreSettings], own: useEdit, other: useCreate }
  ]
  const settingsOf = (page: typeof useCreate | typeof useEdit): unknown => {
    const { recipeId, variantId, models, values } = page.getState()
    return structuredClone({ recipeId, variantId, models, values })
  }
  it.each(pages)('change the settings of the $name page only', async ({ cards: [Model, More], own, other }) => {
    const untouched = settingsOf(other)
    await show(
      <>
        <Model />
        <More />
      </>
    )
    expect(control('Steps')).toBeUndefined()
    await act(async () => box.button('More settings')?.click())
    await change('Steps', '7')
    await act(async () => control('Steps').props.onBlur(undefined))
    expect(own.getState().values.steps).toBe(7)

    await change('Diffusion model', 'other/model.safetensors')
    expect(Object.values(own.getState().models)).toContain('other/model.safetensors')

    const variants = control('Variant').options.map((o) => String(o.getAttribute('value')))
    const next = variants.find((v) => v !== own.getState().variantId) as string
    await change('Variant', next)
    expect(own.getState().variantId).toBe(next)
    expect(settingsOf(other)).toEqual(untouched)
  })
})
