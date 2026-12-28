/// <reference lib="dom" />
// The text field of Settings that saves when it is left (components/settings/PathInput.tsx): what it shows afterwards.
import { act, createElement, type ComponentType } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { miniDom, type MiniNode } from './helpers/miniDom'

// Its import writes a style sheet into the document.
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))
vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => undefined, removeItem: () => undefined })
vi.stubGlobal('window', { addEventListener: () => undefined, removeEventListener: () => undefined, matchMedia: () => ({ matches: false, addEventListener: () => undefined }) })

interface Props {
  value: string
  onCommit: (v: string) => unknown
}
interface Handlers {
  value: string
  onChange: (e: { target: { value: string } }) => void
  onBlur: () => void
}

let box: MiniNode
let root: Root
const show = async (props: Props): Promise<void> => {
  // Components are not part of this project's type check, so their path is not a literal here.
  const path = '../src/renderer/src/components/settings/PathInput.tsx'
  const { PathInput } = (await import(/* @vite-ignore */ path)) as { PathInput: ComponentType<Props> }
  await act(async () => root.render(createElement(PathInput, props)))
}
/** What React gave the field: its text and what it does with events, which this small DOM does not send. */
const field = (): Handlers => {
  const input = box.querySelector('input')! as unknown as Record<string, Handlers>
  return input[Object.keys(input).find((k) => k.startsWith('__reactProps$'))!]
}
const type = async (text: string): Promise<void> => {
  await act(async () => field().onChange({ target: { value: text } }))
  expect(field().value).toBe(text)
  await act(async () => field().onBlur())
}

beforeEach(async () => {
  box = miniDom()
  const { createRoot } = await import('react-dom/client')
  root = createRoot(box as unknown as Element)
})
afterEach(() => act(async () => root.unmount()))

describe('a settings field that saves when it is left', () => {
  it('shows the saved text again when the new one was refused', async () => {
    const onCommit = vi.fn(() => false)
    await show({ value: 'jesdga95/basalt', onCommit })
    await type(' my basalt ')
    expect(onCommit.mock.calls).toEqual([['my basalt']])
    expect(field().value).toBe('jesdga95/basalt')
  })

  it.each([['nothing', undefined], ['an empty text', ''], ['true', true]])('keeps the new text when saving gives %s', async (_what, answer) => {
    const onCommit = vi.fn(() => answer)
    await show({ value: 'C:\\old', onCommit })
    await type('C:\\new')
    expect(field().value).toBe('C:\\new')
    await show({ value: 'C:\\new', onCommit })
    // Left again without a change: nothing to save.
    await act(async () => field().onBlur())
    expect(onCommit).toHaveBeenCalledTimes(1)
  })
})
