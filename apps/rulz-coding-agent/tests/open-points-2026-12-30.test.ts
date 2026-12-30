// The project's top bar in a small window (30 December 2026): the back arrow and the two icon buttons keep their size, and the model keeps more
// of its name. The test page has no layout, so these check the rules on the drawn elements; the widths themselves were
// measured in a browser.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { miniDom, type MiniNode } from './helpers/miniDom'

vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), info: vi.fn(), success: vi.fn() }) }))

// Radix needs a real browser. These stand-ins only keep what is in the bar.
const react = (): Promise<any> => import(/* @vite-ignore */ String('react'))
vi.mock('@radix-ui/react-dialog', () => {
  const none = (): null => null
  return { Root: none, Portal: none, Overlay: none, Content: none, Title: none, Description: none, Close: none }
})
vi.mock('@radix-ui/react-tooltip', async () => {
  const { createElement: h, Fragment } = await react()
  const through = ({ children }: any) => h(Fragment, null, children)
  return { Provider: through, Root: through, Trigger: through, Portal: through, Content: ({ children }: any) => h('i', { role: 'tooltip' }, children) }
})
vi.mock('@radix-ui/react-dropdown-menu', async () => {
  const { createElement: h, Fragment } = await react()
  const through = ({ children }: any) => h(Fragment, null, children)
  const none = (): null => null
  return { Root: through, Trigger: through, Portal: none, Content: through, Item: through, Separator: none }
})

// The path is a variable so that the Node type check does not pull in the window's files or React.
const load = (file: string): Promise<any> => import(/* @vite-ignore */ `../src/renderer/src/${file}`)

let root: MiniNode
let act: (f: () => unknown) => Promise<void>
let h: any
let unmount: (() => void) | undefined

beforeEach(async () => {
  vi.resetModules()
  root = miniDom({ rulz: { invoke: async () => undefined, on: () => () => undefined } })
  const r = await react()
  h = r.createElement
  act = r.act
})
afterEach(async () => {
  await act(() => unmount?.())
  unmount = undefined
  vi.unstubAllGlobals()
})

async function workspace(state: object = {}): Promise<void> {
  const { useApp } = await load('stores/app.ts')
  const m = { id: 'm1', loaded: true }
  useApp.setState({
    settings: { ...DEFAULT_SETTINGS, model: 'm1' },
    connection: { status: 'connected', url: 'http://x', models: [m] }
  })
  const { useWorkspace } = await load('stores/workspace.ts')
  useWorkspace.setState({ project: { path: 'C:\\P\\A', name: 'A', lastOpened: 1 }, tasks: [], timeline: [], notes: [], running: false, run: null, context: null, undos: [], prompt: null, memory: '', ...state })
  const { Workspace } = await load('pages/Workspace.tsx')
  const { createRoot } = await import(/* @vite-ignore */ String('react-dom/client'))
  const r = createRoot(root)
  unmount = () => r.unmount()
  await act(() => r.render(h(Workspace)))
}

const classes = (node: MiniNode | undefined | null): string[] => (node?.getAttribute('class') ?? '').split(' ')

describe('the top bar in a small window (K1)', () => {
  it.each(['Back to your projects', 'Switch to light mode', 'Settings'])('"%s" is never squeezed', async (name) => {
    await workspace()
    expect(classes(root.named(name))).toContain('shrink-0')
  })

  it.each([
    ['Run my app', false],
    ['Stop my app', true]
  ])('"%s" keeps its icon and its name, and drops its words below 1100 px', async (name, running) => {
    await workspace(running ? { run: { running: true, command: 'x', source: 'detected', output: '' } } : {})
    const button = root.querySelector(`[aria-label="${name}"]`)
    const words = button?.querySelectorAll('span').find((s) => s.textContent === name)
    expect(classes(words)).toContain('max-[1099px]:hidden')
    // Without the words, the pointer still finds the name.
    expect(root.querySelectorAll('[role="tooltip"]').map((t) => t.textContent)).toContain(name)
  })

  it('widens the gaps only from 1280 px, where the model name has room for them', async () => {
    await workspace()
    const bar = classes(root.querySelector('header'))
    expect(bar).toContain('min-[1280px]:gap-3')
    expect(bar).not.toContain('min-[1100px]:gap-3')
  })
})
