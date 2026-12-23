// @vitest-environment happy-dom
import { act, createElement } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'

let tries = 0
const init = vi.fn(() => ({ setOption: () => undefined, resize: () => undefined, dispose: () => undefined }))
vi.mock('./charts', () => {
  if (++tries === 1) throw new Error('the connection was lost')
  return { echarts: { init } }
})

it('a chart whose code could not be loaded does not keep the next one from loading it', async () => {
  ;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  const { Chart } = await import('./Chart')
  const show = async () => {
    const root = createRoot(document.body.appendChild(document.createElement('div')))
    await act(async () => { root.render(createElement(Chart, { label: 'x', make: () => ({}), deps: [] })) })
    await act(async () => { await new Promise((r) => setTimeout(r, 100)) })
    return root
  }
  const first = await show()
  expect(init).not.toHaveBeenCalled()
  await act(async () => first.unmount())
  const second = await show()
  expect(init).toHaveBeenCalledTimes(1)
  await act(async () => second.unmount())
})
