// Fixes of the interface audit of 2026-12-27: keyboard focus, arrow keys, and typed changes that were lost without a question.
import { act, useState, type ReactNode } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { Compare } from '@renderer/components/gallery/Compare'
import { LookDialogs } from '@renderer/components/create/LookDialogs'
import { LoraStack } from '@renderer/components/create/LoraStack'
import { WildcardListsDialog } from '@renderer/components/create/WildcardListsDialog'
import { EditLoraStack } from '@renderer/components/edit/EditPanels'
import { PeopleDialog } from '@renderer/components/test/PeopleDialog'
import { PromptsSeeds } from '@renderer/components/test/PromptsSeeds'
import { Button, ConfirmDialog, Dialog, Segmented } from '@renderer/components/ui'
import { VideoLoraStack } from '@renderer/components/video/VideoPanels'
import { BulkEdit } from '@renderer/pages/GalleryPage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { useApp } from '@renderer/stores/app'
import { useCreate } from '@renderer/stores/create'
import { useLikeness } from '@renderer/stores/likeness'
import { usePresets } from '@renderer/stores/presets'
import { useTests } from '@renderer/stores/tests'
import { focused, miniDom, type MiniNode } from './miniDom'
import { boot, teardown, type Harness } from './helpers'

vi.mock('@radix-ui/react-tooltip', () => {
  const pass = ({ children }: { children?: ReactNode }): ReactNode => children
  return { Root: pass, Trigger: pass, Portal: () => null, Content: () => null, Provider: pass }
})
/** Radix's dialog as far as the focus goes: the content is there and focused while open, and once it is gone Radix asks onCloseAutoFocus
 *  where the focus should go; without an answer it goes nowhere, because no dialog here has a Trigger. */
vi.mock('@radix-ui/react-dialog', async () => {
  const { createContext, createElement: h, useContext, useEffect, useRef } = await import('react')
  type Key = { key: string; stopPropagation: () => void }
  type P = { children?: ReactNode; open?: boolean; onOpenChange?: (o: boolean) => void; onCloseAutoFocus?: (e: unknown) => void; onKeyDown?: (e: Key) => void }
  const Ctx = createContext<P>({})
  const Content = ({ children, onCloseAutoFocus, onKeyDown }: P): ReactNode => {
    const { onOpenChange } = useContext(Ctx)
    const el = useRef<{ focus: () => void }>(null)
    useEffect(() => {
      el.current?.focus()
      return () => void setTimeout(() => onCloseAutoFocus?.({ preventDefault: () => undefined }), 0)
    }, [])
    const keys = (e: Key): void => {
      if (e.key !== 'Escape') return onKeyDown?.(e)
      // Only the window on top closes.
      e.stopPropagation()
      onOpenChange?.(false)
    }
    return h('div', { ref: el, role: 'dialog', onKeyDown: keys } as never, children)
  }
  const plain = ({ children }: P): ReactNode => h('div', null, children)
  return {
    Root: (p: P) => (p.open ? h(Ctx.Provider, { value: p }, p.children) : null),
    Portal: ({ children }: P) => children,
    Overlay: () => null,
    Title: plain,
    Description: plain,
    Close: () => null,
    Content
  }
})

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('HTMLFormElement', class {})
vi.stubGlobal('window', { addEventListener: () => undefined, removeEventListener: () => undefined, clearTimeout, setTimeout })

let h: Harness
let box: MiniNode
let root: Root
const show = (ui: ReactNode): Promise<void> => act(async () => root.render(ui))
/** Runs it, and lets the timers of a closing dialog run. */
const go = async (what: () => unknown): Promise<void> => {
  await act(async () => void what())
  await act(async () => new Promise((r) => setTimeout(r, 5)))
}
const click = (label: string): Promise<void> => {
  const b = box.button(label)
  if (!b) throw new Error(`No button "${label}"`)
  b.focus()
  return go(() => b.click())
}
const named = (label: string): MiniNode => box.querySelectorAll(`[aria-label="${label}"]`)[0]
const type = (label: string, value: string): Promise<void> => go(() => named(label).props.onChange({ target: { value } }))
const QUESTION = 'Discard your changes?'

beforeEach(async () => {
  h = await boot()
  box = miniDom()
  root = (await import('react-dom/client')).createRoot(box as unknown as Element)
})
afterEach(async () => {
  await act(async () => root.unmount())
  teardown()
})

describe('closing a dialog', () => {
  function Page({ returnFocus }: { returnFocus?: boolean }): ReactNode {
    const [open, setOpen] = useState(false)
    const [sure, setSure] = useState(false)
    return (
      <>
        <Button onClick={() => setOpen(true)}>Open</Button>
        <Dialog open={open} onOpenChange={setOpen} title="A window" returnFocus={returnFocus}>
          <Button onClick={() => setSure(true)}>Ask</Button>
          <ConfirmDialog open={sure} onOpenChange={setSure} title="Sure?" confirmLabel="Yes" onConfirm={() => setOpen(false)}>
            Text
          </ConfirmDialog>
        </Dialog>
      </>
    )
  }
  const esc = (): Promise<void> => go(() => box.querySelectorAll('[role="dialog"]').at(-1)!.press('Escape'))

  it('gives the focus back to what opened it, one window at a time', async () => {
    await show(<Page />)
    await click('Open')
    await click('Ask')
    await esc()
    expect(focused()).toBe(box.button('Ask'))
    await esc()
    expect(focused()).toBe(box.button('Open'))
  })

  it('goes back past a window that closed together with it', async () => {
    await show(<Page />)
    await click('Open')
    await click('Ask')
    await click('Yes')
    expect(box.querySelectorAll('[role="dialog"]')).toHaveLength(0)
    expect(focused()).toBe(box.button('Open'))
  })

  it('stays in the window below when what opened the question is off by then', async () => {
    function Busy(): ReactNode {
      const [sure, setSure] = useState(false)
      const [busy, setBusy] = useState(false)
      return (
        <Dialog open onOpenChange={() => undefined} title="A window">
          <Button disabled={busy} onClick={() => setSure(true)}>Copy</Button>
          <ConfirmDialog open={sure} onOpenChange={setSure} title="Sure?" confirmLabel="Yes" onConfirm={() => setBusy(true)}>
            Text
          </ConfirmDialog>
        </Dialog>
      )
    }
    await show(<Busy />)
    await click('Copy')
    await click('Yes')
    expect(focused()).toBe(box.querySelectorAll('[role="dialog"]')[0])
  })

  it('leaves the focus alone where the window asks for that', async () => {
    await show(<Page returnFocus={false} />)
    await click('Open')
    box.button('Ask')!.focus()
    await esc()
    expect(focused()).toBeNull()
  })
})

describe('typed changes in a window with saved entries', () => {
  it('Wildcard lists: asks before closing, switching and starting a new list; not after a save', async () => {
    await usePresets.getState().saveList({ name: 'one', lines: ['a'] })
    usePresets.getState().setListsOpen(true)
    await show(<WildcardListsDialog />)
    await type('List entries', 'typed')
    await click('Close')
    expect(box.textContent).toContain(QUESTION)
    await click('Keep editing')
    expect(box.textContent).not.toContain(QUESTION)
    expect(named('List entries').props.value).toBe('typed')
    await click('one1')
    await click('Discard')
    expect(named('List entries').props.value).toBe('a')
    await type('List entries', 'b\n\n')
    await click('Save changes')
    await click('New list')
    expect(box.textContent).not.toContain(QUESTION)
    await type('List name', 'x')
    await click('Close')
    await click('Discard')
    expect(usePresets.getState().listsOpen).toBe(false)
  })

  it('Looks: asks before Duplicate, and shows the copy after it', async () => {
    const { recipeId } = useCreate.getState()
    const look = await usePresets.getState().saveLook({ name: 'Soft', settings: { recipeId, values: {}, loras: [] } as never, before: '', after: '' })
    usePresets.getState().setManageOpen(true)
    await show(<LookDialogs />)
    const entry = (name: string): MiniNode => named('Looks').all((n) => n.nodeName === 'BUTTON' && n.textContent.startsWith(name)).at(-1)!
    await go(() => entry(look!.name).click())
    await type('Text before the prompt', 'typed')
    await click('Duplicate')
    expect(usePresets.getState().looks).toHaveLength(1)
    await click('Discard')
    expect(usePresets.getState().looks).toHaveLength(2)
    expect(named('Look name').props.value).toBe('Soft copy')
    await type('Look name', 'Hard ')
    await click('Save changes')
    await click('Close')
    expect(usePresets.getState().manageOpen).toBe(false)
  })

  it('People: asks before closing; a saved person closes at once', async () => {
    useLikeness.setState({ people: [{ id: 'p', name: 'Ann', photos: ['C:\\a.png'], bodyPhotos: [] }], dialogOpen: true } as never)
    await show(<PeopleDialog />)
    await click('Ann1')
    await click('Remove a.png')
    await click('Close')
    expect(box.textContent).toContain(QUESTION)
    await click('Discard')
    expect(useLikeness.getState().dialogOpen).toBe(false)
    await go(() => useLikeness.getState().setDialogOpen(true))
    await click('Ann1')
    await click('Close')
    expect(useLikeness.getState().dialogOpen).toBe(false)
  })

  it('Prompt sets: asks before another set, and closing keeps the text', async () => {
    useTests.setState({ promptSets: [{ id: 's', name: 'Set', prompts: ['a'] }] } as never)
    await show(<PromptsSeeds />)
    await click('Manage sets')
    await type('Prompts, one per line', 'typed')
    await click('Close')
    expect(box.textContent).not.toContain(QUESTION)
    await click('Manage sets')
    expect(named('Prompts, one per line').props.value).toBe('typed')
    await click('Set1')
    expect(named('Prompts, one per line').props.value).toBe('typed')
    await click('Discard')
    expect(named('Prompts, one per line').props.value).toBe('a')
  })
})

describe('LoRAs by keyboard', () => {
  it.each([
    ['Create', LoraStack],
    ['Edit', EditLoraStack],
    ['Video', VideoLoraStack]
  ])('%s: Esc in the search goes back to Add LoRA', async (_page, Stack) => {
    await show(<Stack />)
    await click('Add LoRA')
    named('Search LoRAs').focus()
    await go(() => focused()!.press('Escape'))
    expect(named('Search LoRAs')).toBeUndefined()
    expect(focused()).toBe(box.button('Add LoRA'))
  })

  it.each(['Enter', 'Escape'])('%s in the trigger words goes back to the pencil', async (key) => {
    useCreate.setState({ loras: [{ file: 'a.safetensors', strength: 1, candidates: ['w'], off: [] }] } as never)
    await show(<LoraStack />)
    expect(focused()).toBeNull()
    await click('Edit trigger words')
    named('Trigger words, separated by commas').focus()
    let prevented = false
    await go(() => (prevented = focused()!.press(key)))
    expect(focused()).toBe(box.button('Edit trigger words'))
    // Else the same Enter presses the pencil that has just got the focus.
    if (key === 'Enter') expect(prevented).toBe(true)
  })
})

describe('segmented choices', () => {
  function Choice(): ReactNode {
    const [value, setValue] = useState('b')
    return <Segmented label="Pick" value={value} onChange={setValue} options={['a', 'b', 'c'].map((v) => ({ value: v, label: v }))} />
  }

  it('is one Tab stop, and the arrows, Home and End choose', async () => {
    await show(<Choice />)
    const stops = (): string[] => box.querySelectorAll('[role="radio"]').filter((n) => (n.props as { tabIndex?: unknown }).tabIndex === 0).map((n) => n.textContent)
    expect(stops()).toEqual(['b'])
    for (const [key, to] of [['ArrowRight', 'c'], ['ArrowDown', 'a'], ['End', 'c'], ['Home', 'a']]) {
      await go(() => box.button(stops()[0])!.press(key))
      expect(stops()).toEqual([to])
      expect(focused()).toBe(box.button(to))
    }
  })

  it('leaves Left and Right to the next picture in the comparison of the detail view', async () => {
    await show(<Compare before="a" after="b" width={10} height={10} />)
    expect(box.button('Fit')!.press('ArrowRight')).toBe(false)
    await go(() => box.button('Fit')!.press('ArrowDown'))
    expect(box.button('100%')!.getAttribute('aria-checked')).toBe('true')
  })
})

describe('Remove tag of the selected pictures', () => {
  it('removes only when its button is pressed', async () => {
    const tagMany = vi.fn(async () => undefined)
    const items = [{ id: 'p', tags: ['keeper', 'old'] }] as never
    await show(<BulkEdit selected={['p']} items={items} tags={[]} busy={false} rateMany={async () => undefined} tagMany={tagMany} />)
    const select = box.all((n) => n.nodeName === 'SELECT')[0]
    await go(() => select.props.onChange({ target: { value: 'keeper' } }))
    await go(() => select.props.onChange({ target: { value: 'old' } }))
    expect(tagMany).not.toHaveBeenCalled()
    await click('Remove tag')
    expect(tagMany.mock.calls).toEqual([[['p'], 'old', 'remove']])
    // Nothing stays chosen for the next pictures.
    expect(box.button('Remove tag')!.hasAttribute('disabled')).toBe(true)
  })
})

describe('changing the library folder', () => {
  it('says that the pictures stay in the old one', async () => {
    await show(<SettingsPage />)
    expect(box.textContent).toContain('Changing the folder does not move your pictures.')
    const before = useApp.getState().settings!
    h.fake.settings.chooseLibraryDir = async () => before
    await useApp.getState().chooseLibraryDir()
    expect(h.infos).toEqual([])
    h.fake.settings.chooseLibraryDir = async () => ({ ...before, libraryDir: 'D:\\new' })
    await useApp.getState().chooseLibraryDir()
    expect(h.infos).toEqual([expect.stringContaining(before.libraryDir)])
  })
})
