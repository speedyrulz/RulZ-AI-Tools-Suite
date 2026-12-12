// @vitest-environment happy-dom
// Back on the Runs page from another tab: the list drawn at once from the last fetch, then refreshed.
import { act, createElement } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

const getJson = vi.fn()
vi.mock('./api', async (orig) => ({ ...(await orig<typeof import('./api')>()), getJson: (p: string) => getJson(p) }))
vi.mock('./store', async (orig) => ({ ...(await orig<typeof import('./store')>()), useLiveTopics: () => {} }))

const { forgetRunsList, useRunsList } = await import('./useRuns')

let seen: { loaded: boolean; count: number | null }[] = []
function Probe() {
  const l = useRunsList()
  seen.push({ loaded: l.loaded, count: l.data ? (l.data as unknown as { runs: unknown[] }).runs.length : null })
  return null
}

let root: Root | null = null
let host: HTMLElement | null = null
const mount = async () => {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(createElement(Probe)) })
}
const unmount = () => {
  act(() => root?.unmount())
  host?.remove()
}

afterEach(() => {
  unmount()
  forgetRunsList()
  getJson.mockReset()
  seen = []
})

describe('useRunsList keeps the last list', () => {
  it('shows "loading" only the first time; a second page draws the kept list at once and refreshes it', async () => {
    getJson.mockResolvedValueOnce({ rev: '1', runs: [{ id: 'a' }] })
    await mount()
    expect(seen[0]).toEqual({ loaded: false, count: null })
    expect(seen[seen.length - 1]).toEqual({ loaded: true, count: 1 })
    unmount()

    seen = []
    getJson.mockResolvedValueOnce({ rev: '2', runs: [{ id: 'a' }, { id: 'b' }] })
    await mount()
    expect(seen[0]).toEqual({ loaded: true, count: 1 }) // the kept list, no "Loading the runs."
    expect(seen[seen.length - 1]).toEqual({ loaded: true, count: 2 }) // then the fresh one
    expect(getJson).toHaveBeenCalledTimes(2)
  })

  it('a page left behind whose answer comes late does not replace a newer kept list', async () => {
    let lateDone: (v: unknown) => void = () => undefined
    getJson.mockReturnValueOnce(new Promise((r) => { lateDone = r }))
    await mount() // its fetch is still on its way
    unmount()
    getJson.mockResolvedValueOnce({ rev: '2', runs: [{ id: 'a' }, { id: 'b' }] })
    await mount() // the newer page fetches and keeps 2 runs
    unmount()
    await act(async () => { lateDone({ rev: '1', runs: [{ id: 'a' }] }) })
    seen = []
    getJson.mockReturnValueOnce(new Promise(() => undefined))
    await mount()
    expect(seen[0]).toEqual({ loaded: true, count: 2 }) // the newer list, not the late one
  })
})
